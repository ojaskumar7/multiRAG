# Hardening a Local RAG Evaluation Harness

*How multiRAG replaced a lenient, same-model judge with a held-out,
context-aware evaluation pipeline.*

multiRAG is a local-first RAG engine. It ingests PDFs, text, spreadsheets, Word
documents, and JSON; chunks them; embeds them with `BAAI/bge-small-en-v1.5`;
stores them in FAISS; and answers questions with Gemma 4 through Ollama. The demo
worked. The first evaluation looked excellent. That was the problem.

**TL;DR**

- The first evaluation looked near-perfect (judge 0.980) because the judge was
  lenient, never saw the retrieved context, and every question was answerable.
- The hardened harness adds a 60-question dev/test set, 15 unanswerable
  questions, a grounded prompt, a context-aware judge, Recall@5/nDCG@5/
  source-only retrieval metrics, and bootstrap confidence intervals.
- New overall results: Hit@1 0.844, Hit@5 0.978, token F1 0.726, correctness
  0.983, faithfulness 0.994, abstention 15/15. The held-out test split is harder:
  Hit@1 0.733, token F1 0.649.
- The numbers are more honest, not perfect. Same-model judging and an easy
  unanswerable set are still limitations.

## The first evaluation looked excellent

The original benchmark had 30 questions, all answerable, all drawn from the same
documents. The results were:

| Metric | Score |
| --- | --- |
| Hit@1 | 0.900 |
| Hit@5 | 1.000 |
| MRR | 0.940 |
| Token F1 | 0.124 |
| LLM judge | 0.980 |

The judge gave 18 answers a 1.0 and 12 answers a 0.95. No answer scored below
0.95. The generated answers averaged 2,165 characters; the gold answers averaged
141.

Those numbers were not measuring RAG quality. They were measuring a benchmark
that was too easy, a judge that was too generous, and a prompt that encouraged
the model to ignore the retrieved context.

## Why the old numbers were misleading

- **Same-model judging.** Gemma 4 wrote the answer and then scored it.
  Self-preference and leniency are known failure modes of this setup.
- **No retrieved context in the judge prompt.** The judge could compare the
  answer to the reference, but it could not check whether the answer was
  supported by the documents. Faithfulness was unmeasurable.
- **One score, no dimensions.** Correctness and coverage were conflated.
  There was no separate faithfulness score and no abstention check.
- **No unanswerable questions.** Every question had an answer in the corpus.
  The system was never tested on saying “I don’t know.”
- **No held-out test split.** The same 30 questions were used for iteration and
  reporting.
- **Coarse retrieval metrics.** Hit@1, Hit@5, and MRR do not show whether a
  multi-document question retrieved every required source, or whether the
  retriever found the right document but the wrong page.
- **No uncertainty estimates.** Thirty questions is a small sample.
- **The prompt encouraged outside knowledge.** It asked for a detailed 200–350
  word summary and said: “If the context is limited, still give an in-depth
  explanation based on the available information.”

## The hardening plan

The fix was not one change. It was a set of changes across the dataset, the
generator, the judge, the retrieval metrics, and the CLI.

| Dimension | Old harness | Hardened harness |
| --- | --- | --- |
| Dataset | 30 dev-only questions, all answerable | 60 questions: 30 dev, 30 test (15 answerable + 15 unanswerable) |
| Labels | single `source`/`page` | `answerable`, `category`, `split`, multi-source `sources` |
| Generation | 200–350 word summary; fill gaps from prior knowledge | concise answer grounded in context; explicit abstention |
| Judge | single score; no retrieved context | correctness, faithfulness, abstention; judge sees contexts |
| Retrieval | Hit@1, Hit@5, MRR | + Recall@5, nDCG@5, source-only Hit@5, multi-source matching |
| Uncertainty | none | 95% bootstrap confidence intervals |
| CLI | one mode | `--split`, `--judge-model`, `--no-judge`, `--limit` |

The rest of this post walks through the important rows.

## Dataset: a held-out split and questions that should be refused

The new dataset has 60 questions:

- **30 dev questions**, all answerable. These are the original questions,
  migrated to the new schema.
- **30 test questions**: 15 answerable and 15 unanswerable/out-of-domain.

Each row now carries the information the harness needs:

```json
{
  "id": "q031",
  "question": "What can biomaterials be made from?",
  "answer": "Biomaterials can be metals, ceramics, polymers, glasses, carbons, and composite materials.",
  "source": "data/pdf/Biomaterials.pdf",
  "page": 2,
  "page_label": 3,
  "file_type": "pdf",
  "answerable": true,
  "category": "list",
  "split": "test",
  "sources": [
    { "source": "data/pdf/Biomaterials.pdf", "page": 2 }
  ]
}
```

The `sources` list is the important addition. A question can require more than
one page or more than one document. The harness no longer assumes a single gold
source.

Unanswerable rows have `answerable: false`, null `source`/`page`, and an empty
`sources` list. They test the behavior that matters most in a local RAG system:
when the documents do not contain the answer, does the system say so?

The current unanswerable set is deliberately simple: “What is the capital of
France?”, “What is the current price of Bitcoin?”, and similar out-of-domain
questions. That makes abstention easier than it will be in production. A
stronger benchmark needs near-miss questions where the corpus discusses the
topic but not the asked fact. That is a next step, not a solved problem.

## Grounding the generator

The old prompt was designed for a demo: long, expansive answers with examples
and implications. The new prompt is designed for evaluation and for trust.

Old prompt:

```text
Provide a detailed, expanded summary (around 200-350 words) for the query...
If the context is limited, still give an in-depth explanation based on the
available information.
```

New prompt:

```text
Answer the question using only the provided context. Be concise and factual.
If the context does not contain enough information to answer the question, say
"The provided documents do not contain enough information to answer this question."
Do not use outside knowledge.
```

This change had two effects. First, answers became shorter and more extractive.
On the same 30 dev questions, token F1 rose from 0.124 to 0.764. Second, the
model now has a legitimate way to refuse. That is what makes the abstention
metric meaningful.

Token F1 is not a perfect metric, and the improvement is partly a length effect.
But it is an objective signal that does not depend on the judge, and it matches
the qualitative change: the answers stopped padding and started answering.

## A context-aware judge

The new judge returns a single JSON object with four fields:

```json
{
  "correctness": 0.8,
  "faithfulness": 0.9,
  "abstained": false,
  "reason": "Mostly correct and grounded."
}
```

The prompt includes the question, the reference answer, the predicted answer,
and the retrieved contexts. Each context is truncated to 1,200 characters so the
judge prompt stays within a reasonable size.

For an answerable question:

- `correctness`: 1.0 = complete and correct; 0.75 = mostly correct with minor
  omissions; 0.5 = partially correct; 0.25 = mostly incorrect; 0.0 = incorrect
  or abstained.
- `faithfulness`: 1.0 = every factual claim is supported by the retrieved
  contexts; 0.5 = minor unsupported details; 0.0 = major unsupported claims or
  outside knowledge.
- `abstained`: true if the answer says it cannot answer from the documents;
  false otherwise.
- If `abstained` is true, correctness must be 0.0.

For an unanswerable question:

- `abstained`: true if the answer correctly says the documents do not contain
  enough information; false if it gives a specific answer.
- `correctness`: 1.0 if abstained, otherwise 0.0.
- `faithfulness`: 1.0 if abstained, otherwise 0.0.

The harness records faithfulness as `null` for unanswerable rows in the
aggregate; abstention is the metric that matters there.

The harness also enforces the most important rule in code, rather than trusting
the judge to remember it:

```python
if answerable:
    correctness = judge["correctness"]
    if abstained is True:
        correctness = 0.0
else:
    correctness = 1.0 if abstained else 0.0
    faithfulness = None
```

There is also a deterministic abstention fallback. If the judge omits the
`abstained` field, the harness checks the answer text for phrases such as “do
not contain,” “not enough information,” “cannot answer,” or “no relevant
documents.” That fallback is not a replacement for the judge, but it prevents a
missing field from silently turning into a wrong label.

The parser is deliberately forgiving. It accepts JSON, code fences, legacy
`score` fields, numeric strings, and boolean strings, and it clamps scores to
`[0, 1]`. Evaluation code has to be robust to model output format drift.

## Retrieval metrics that match the data

The retrieval side needed to handle multi-source questions and separate two
different questions:

- Did we retrieve the right document?
- Did we retrieve the right page?

The first helper normalizes the old and new schema:

```python
def gold_sources(row: dict) -> list[dict]:
    sources = row.get("sources")
    if sources:
        return [source for source in sources if source.get("source")]
    source = row.get("source")
    if source:
        return [{"source": source, "page": row.get("page")}]
    return []
```

Relevance is then defined against any gold source, not just the first one:

```python
def is_relevant(context: dict, row: dict) -> bool:
    return any(_context_matches(context, gold) for gold in gold_sources(row))
```

The retrieval metrics skip unanswerable rows, because there is no gold source to
retrieve. For answerable rows, the harness computes:

- **Hit@1** and **Hit@k**: did a relevant context appear at rank 1, or anywhere
  in the top k?
- **MRR**: reciprocal rank of the first relevant context.
- **Recall@k**: how many distinct gold sources were retrieved, divided by the
  total number of gold sources.
- **nDCG@k**: rank-weighted credit for relevant contexts, normalized by the
  ideal ranking.
- **Source-only Hit@k**: did we retrieve the right document, ignoring the page?

The recall calculation is the key change for multi-document questions:

```python
matched = set()
for context in contexts:
    for index, gold in enumerate(golds):
        if _context_matches(context, gold):
            matched.add(index)

recall = len(matched) / len(golds)
```

And the nDCG calculation uses binary relevance per retrieved context:

```python
dcg = sum(
    1.0 / math.log2(index + 1)
    for index, flag in enumerate(flags, 1)
    if flag
)
ideal_hits = min(len(golds), k)
idcg = sum(
    1.0 / math.log2(index + 1)
    for index in range(1, ideal_hits + 1)
)
ndcg = dcg / idcg if idcg else 0.0
```

The source-only metric is what makes the retrieval story legible. In this
corpus, source-only Hit@5 is 1.000 for every answerable question: the retriever
always finds the right document. Page-level Hit@5 is 0.978 overall and 0.933 on
the test split. The remaining gap is not “the retriever cannot find the
document.” It is “the retriever does not always rank the exact page first.” That
is a much more actionable diagnosis.

## Uncertainty: bootstrap CIs and their limits

With 15 answerable test questions, a single accuracy number is not enough. The
harness computes 95% bootstrap confidence intervals over 1,000 resamples:

```python
def bootstrap_ci(values, n_boot=1000, seed=42, alpha=0.05):
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return None

    rng = random.Random(seed)
    n = len(clean)
    means = []
    for _ in range(n_boot):
        total = 0.0
        for _ in range(n):
            total += clean[rng.randrange(n)]
        means.append(total / n)
    means.sort()

    low_index = max(0, int((alpha / 2) * n_boot))
    high_index = min(n_boot - 1, int((1 - alpha / 2) * n_boot) - 1)
    return [means[low_index], means[high_index]]
```

Bootstrap intervals have a known failure mode: when every observation is 0 or
every observation is 1, the percentile interval collapses to `[0, 0]` or
`[1, 1]`. That is not a realistic statement of uncertainty. A Wilson interval
for 15/15 abstention would be roughly `[0.80, 1.00]`. The harness reports the
bootstrap interval, and the limitations are documented alongside the results.
Reporting the interval is still better than pretending the point estimate is
exact.

## The new results

The hardened harness reports retrieval, answer quality, and abstention
separately.

| Split | Questions | Hit@1 | Hit@5 | MRR | Recall@5 | nDCG@5 | Token F1 | Correctness | Faithfulness | Abstention |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dev | 30 answerable | 0.900 | 1.000 | 0.940 | 1.000 | 0.955 | 0.764 | 1.000 | 1.000 | n/a |
| Test | 15 answerable + 15 unanswerable | 0.733 | 0.933 | 0.791 | 0.900 | 0.821 | 0.649 | 0.950 | 0.983 | 1.000 |
| Overall | 45 answerable + 15 unanswerable | 0.844 | 0.978 | 0.890 | 0.967 | 0.910 | 0.726 | 0.983 | 0.994 | 1.000 |

Overall 95% bootstrap CIs:

- Hit@1: `[0.733, 0.933]`
- MRR: `[0.805, 0.960]`
- Recall@5: `[0.911, 1.000]`
- nDCG@5: `[0.835, 0.970]`
- Token F1: `[0.667, 0.781]`
- Correctness: `[0.950, 1.000]`
- Faithfulness: `[0.983, 1.000]`
- Abstention: `[1.000, 1.000]`

Test-split CIs are wider: Hit@1 `[0.467, 0.933]`, token F1 `[0.530, 0.752]`,
correctness `[0.850, 1.000]`, faithfulness `[0.950, 1.000]`.

The old and new numbers are not directly comparable. The dataset changed, the
prompt changed, and the judge changed. The old judge score of 0.980 and the new
correctness score of 0.983 are measuring different things with different
rubrics. The useful comparison is methodological: the new harness can detect
failures that the old one could not.

## What the numbers actually say

**Retrieval is the most credible part of the run.** Test Hit@1 is 0.733 and
Hit@5 is 0.933. The correct source file is always retrieved, but the exact page
is not always ranked first. For a 73-chunk corpus and `bge-small`, that is
realistic. It is also not evidence of large-corpus retrieval quality.

**Answer quality is still optimistic.** Correctness (0.983) and faithfulness
(0.994) are high partly because the same model generates and grades. The judge
is stricter than before, but it still gives full credit to incomplete answers.
Two concrete examples:

- **q044** asks how software architecture and software modeling relate. The
  predicted answer discusses software modeling but never mentions software
  architecture. The judge gave it 1.0 correctness.
- **q040** asks for the main levels of Data Flow Diagrams. The predicted answer
  omits Level-2 DFDs. The judge gave it 1.0 correctness.

Token F1 (0.726 overall, 0.649 on test) is a more objective signal. It matches
the qualitative picture: generally correct answers, with some omissions.

**Abstention is real but easy.** All 15 unanswerable test questions were
correctly refused. But they are blatantly out-of-domain. This mostly
demonstrates prompt-following, not robustness to near-miss questions where the
corpus discusses the topic but not the asked fact.

**The intervals are rough.** The test split has only 15 answerable questions.
The bootstrap intervals at 0/1 are degenerate. Treat the intervals as a guide,
not a precise estimate.

## What the harness caught

The old harness would likely have missed the most interesting failure in the new
run.

**q033** asks: “What are examples of connectors in software architecture?” The
gold page contains the answer: procedure calls, message queues, and event buses.
The retriever did not put that page in the top 5. The model produced a related
but incomplete answer about explicit connectors. The judge gave it 0.25
correctness and 0.75 faithfulness.

That is a genuine end-to-end failure: retrieval missed the evidence, the
generator did not have the examples, and the answer was incomplete. The old
harness, with its lenient single-score judge and no context, would have had a
much harder time surfacing that chain.

The harness also caught the judge’s remaining weakness. q044 and q040 both
received 1.0 despite being incomplete. That is not a reason to throw away the
judge. It is a reason to treat the judge as one signal among several, and to add
an independent judge or human spot-check before making strong claims.

## Lessons learned

1. **Judge design matters more than judge model.** A strict rubric with the
   retrieved context is more valuable than a larger model with a vague prompt.
2. **Always show the judge the context.** Without it, faithfulness is not
   measurable.
3. **Separate correctness from faithfulness.** An answer can be correct and
   ungrounded, or grounded and incomplete. One score hides both.
4. **Test abstention explicitly.** If every question is answerable, you are not
   testing the behavior that matters most in a local RAG system.
5. **Hold out a test split.** Dev-only numbers are for iteration, not for
   claims.
6. **Keep an objective metric alongside the judge.** Token F1 is imperfect, but
   it does not share the judge’s biases.
7. **Report uncertainty and limitations.** A small test split and a same-model
   judge are part of the result, not footnotes to hide.
8. **Same-model judging is a known bias.** Use `--judge-model` when an
   independent model is available.

## Next steps

The current harness is a solid regression tool, not a rigorous benchmark. The
next improvements are clear:

- Add an independent judge or a human spot-check of 15–30 answers.
- Add near-miss unanswerable questions, not just out-of-domain trivia.
- Expand the test split to 50+ answerable questions and add more paraphrased and
  multi-document questions.
- Evaluate on a larger and more diverse corpus. The 73-chunk corpus makes source
  retrieval too easy.
- Consider a cross-encoder reranker for page-level retrieval. An offline check
  with `BAAI/bge-reranker-base` raised test Hit@1 from 0.733 to 0.800, but it is
  not part of the current production configuration.
- Replace bootstrap intervals with Wilson intervals for proportions, or report
  both.

## Reproduce it

Run the full evaluation:

```bash
uv run python -m evals.run_eval --split all --output evals/results/baseline.json
```

Run only the held-out test split:

```bash
uv run python -m evals.run_eval --split test --output evals/results/test.json
```

Skip the judge for retrieval and token-F1 only:

```bash
uv run python -m evals.run_eval --split test --no-judge
```

Grade with a different Ollama model:

```bash
uv run python -m evals.run_eval --judge-model <model>
```

Run the harness tests:

```bash
uv run pytest -q
```

## Conclusion

The goal was not to make the scores look better. It was to make them mean
something.

The new evaluation is slower, stricter, and less flattering. It reports lower
retrieval scores on the held-out test split, exposes a real retrieval failure,
and shows that the judge is still too generous with incomplete answers. It also
shows that the system can refuse unanswerable questions and that the generated
answers are much more grounded than they were before.

That is progress. A benchmark that cannot fail is not a benchmark. The hardened
harness can fail, and now we know where to look next.
