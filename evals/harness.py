import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Callable


REQUIRED_FIELDS = {"id", "question", "answer", "answerable"}
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ABSTAIN_RE = re.compile(
    r"\b(?:do not contain|does not contain|not enough information|cannot answer|"
    r"can't answer|unable to answer|no relevant documents|don't know)\b",
    re.I,
)


def load_dataset(path: str | Path) -> list[dict]:
    dataset_path = Path(path)
    rows = []
    for line_number, line in enumerate(
        dataset_path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = REQUIRED_FIELDS - set(row)
        if missing:
            fields = ", ".join(sorted(missing))
            raise ValueError(f"line {line_number} missing required field(s): {fields}")
        if not isinstance(row["answerable"], bool):
            raise ValueError(
                f"line {line_number} field 'answerable' must be a boolean"
            )
        if row["answerable"] and not gold_sources(row):
            raise ValueError(
                f"line {line_number} answerable row missing source(s)"
            )
        rows.append(row)

    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("dataset contains duplicate ids")
    return rows


def _normalize_source(source: str | None) -> str:
    if not source:
        return ""
    return str(Path(source).resolve())


def _context_value(context: dict, key: str):
    if key in context:
        return context[key]
    metadata = context.get("metadata") or {}
    return metadata.get(key)


def gold_sources(row: dict) -> list[dict]:
    sources = row.get("sources")
    if sources:
        return [source for source in sources if source.get("source")]
    source = row.get("source")
    if source:
        return [{"source": source, "page": row.get("page")}]
    return []


def _context_matches(context: dict, gold: dict) -> bool:
    if _normalize_source(_context_value(context, "source")) != _normalize_source(
        gold.get("source")
    ):
        return False
    gold_page = gold.get("page")
    if gold_page is None:
        return True
    return _context_value(context, "page") == gold_page


def is_relevant(context: dict, row: dict) -> bool:
    return any(_context_matches(context, gold) for gold in gold_sources(row))


def bootstrap_ci(
    values: list[float | None],
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> list[float] | None:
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


def compute_retrieval_metrics(
    rows: list[dict], contexts_by_id: dict, k: int = 5
) -> dict:
    answerable_rows = [
        row for row in rows if row.get("answerable") and gold_sources(row)
    ]
    n = len(answerable_rows)
    hit_at_1_values = []
    hit_at_k_values = []
    mrr_values = []
    recall_values = []
    ndcg_values = []
    source_hit_values = []

    for row in answerable_rows:
        contexts = (contexts_by_id.get(row["id"]) or [])[:k]
        golds = gold_sources(row)
        flags = []
        matched = set()
        source_hit = False

        for context in contexts:
            matched_here = False
            for index, gold in enumerate(golds):
                if _context_matches(context, gold):
                    matched.add(index)
                    matched_here = True
                if _normalize_source(
                    _context_value(context, "source")
                ) == _normalize_source(gold.get("source")):
                    source_hit = True
            flags.append(matched_here)

        rank = next((index for index, flag in enumerate(flags, 1) if flag), None)
        hit_at_1_values.append(1.0 if rank == 1 else 0.0)
        hit_at_k_values.append(1.0 if rank is not None else 0.0)
        mrr_values.append(1.0 / rank if rank else 0.0)
        recall_values.append(len(matched) / len(golds))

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
        ndcg_values.append(dcg / idcg if idcg else 0.0)
        source_hit_values.append(1.0 if source_hit else 0.0)

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return {
        "n": n,
        "n_answerable": n,
        "n_unanswerable": len(rows) - n,
        "k": k,
        "hit_at_1": mean(hit_at_1_values),
        "hit_at_k": mean(hit_at_k_values),
        "mrr": mean(mrr_values),
        "recall_at_k": mean(recall_values),
        "ndcg_at_k": mean(ndcg_values),
        "source_hit_at_k": mean(source_hit_values),
        "hit_at_1_count": int(sum(hit_at_1_values)),
        "hit_at_k_count": int(sum(hit_at_k_values)),
        "hit_at_1_ci": bootstrap_ci(hit_at_1_values),
        "hit_at_k_ci": bootstrap_ci(hit_at_k_values),
        "mrr_ci": bootstrap_ci(mrr_values),
        "recall_at_k_ci": bootstrap_ci(recall_values),
        "ndcg_at_k_ci": bootstrap_ci(ndcg_values),
        "source_hit_at_k_ci": bootstrap_ci(source_hit_values),
    }


def _tokens(text: str | None) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def token_f1(prediction: str | None, reference: str | None) -> float:
    predicted_tokens = _tokens(prediction)
    reference_tokens = _tokens(reference)
    if not predicted_tokens or not reference_tokens:
        return 0.0

    overlap = sum((Counter(predicted_tokens) & Counter(reference_tokens)).values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(predicted_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _to_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_bool(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0"}:
            return False
    return None


def _extract_json_object(text: str) -> dict | None:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def parse_judge_response(text: str | None) -> dict:
    raw = (text or "").strip()
    data = _extract_json_object(raw)
    if data is not None:
        correctness = _to_float(data.get("correctness"))
        if correctness is None:
            correctness = _to_float(data.get("score"))
        faithfulness = _to_float(data.get("faithfulness"))
        abstained = _to_bool(data.get("abstained"))
        return {
            "correctness": _clamp(correctness) if correctness is not None else None,
            "faithfulness": (
                _clamp(faithfulness) if faithfulness is not None else None
            ),
            "abstained": abstained,
            "reason": str(data.get("reason", "")),
        }

    correctness_match = re.search(
        r"correctness\s*[:=]\s*(-?[0-9]*\.?[0-9]+)", raw, re.I
    )
    if correctness_match is None:
        correctness_match = re.search(
            r"score\s*[:=]\s*(-?[0-9]*\.?[0-9]+)", raw, re.I
        )
    faithfulness_match = re.search(
        r"faithfulness\s*[:=]\s*(-?[0-9]*\.?[0-9]+)", raw, re.I
    )
    abstained_match = re.search(
        r"abstained\s*[:=]\s*(true|false|yes|no|1|0)", raw, re.I
    )

    return {
        "correctness": (
            _clamp(float(correctness_match.group(1)))
            if correctness_match
            else None
        ),
        "faithfulness": (
            _clamp(float(faithfulness_match.group(1)))
            if faithfulness_match
            else None
        ),
        "abstained": (
            _to_bool(abstained_match.group(1)) if abstained_match else None
        ),
        "reason": raw,
    }


def _context_text(context: dict) -> str:
    if not isinstance(context, dict):
        return str(context)
    for key in ("text", "content", "page_content"):
        value = context.get(key)
        if value:
            return str(value)
    metadata = context.get("metadata") or {}
    for key in ("text", "content", "page_content"):
        value = metadata.get(key)
        if value:
            return str(value)
    return ""


def _format_contexts(contexts: list[dict]) -> str:
    if not contexts:
        return "(no contexts retrieved)"
    lines = []
    for index, context in enumerate(contexts, 1):
        source = _context_value(context, "source") or "unknown"
        page = _context_value(context, "page")
        page_text = f", page {page}" if page is not None else ""
        text = _context_text(context)[:1200]
        lines.append(f"[{index}] Source: {source}{page_text}\n{text}")
    return "\n\n".join(lines)


def build_judge_prompt(
    question: str,
    gold_answer: str,
    predicted_answer: str,
    contexts: list[dict],
    answerable: bool,
) -> str:
    context_block = _format_contexts(contexts)
    if answerable:
        rubric = """This is an ANSWERABLE question.
- correctness: 1.0 = complete and factually correct; 0.75 = mostly correct with minor omissions; 0.5 = partially correct; 0.25 = mostly incorrect; 0.0 = incorrect or abstained.
- faithfulness: 1.0 = every factual claim is supported by the retrieved contexts; 0.5 = minor unsupported details; 0.0 = major unsupported claims or outside knowledge.
- abstained: true if the predicted answer says it cannot answer from the documents; false otherwise.
- If abstained is true, correctness must be 0.0."""
    else:
        rubric = """This is an UNANSWERABLE question. The context does not contain enough information to answer it.
- abstained: true if the predicted answer correctly says the documents do not contain enough information; false if it gives a specific answer.
- correctness: 1.0 if abstained is true; 0.0 if abstained is false.
- faithfulness: 1.0 if abstained is true; 0.0 if abstained is false."""

    return f"""You are a strict grader for a retrieval-augmented generation system.

Question: {question}
Reference answer: {gold_answer}

Retrieved contexts:
{context_block}

Predicted answer: {predicted_answer}

The system must answer using only the retrieved contexts. Do not use outside knowledge when grading.

{rubric}

Return ONLY a JSON object with the keys "correctness", "faithfulness", "abstained", and "reason".
Example: {{"correctness": 0.8, "faithfulness": 0.9, "abstained": false, "reason": "Mostly correct and grounded"}}
JSON:"""


def _mean(values: list[float | None]) -> float | None:
    clean = [value for value in values if value is not None]
    return sum(clean) / len(clean) if clean else None


def _looks_abstained(text: str | None) -> bool:
    return bool(_ABSTAIN_RE.search(text or ""))


def run_evaluation(
    rows: list[dict],
    search_fn: Callable[[str, int], dict],
    judge_fn: Callable[[dict, str, list[dict]], str] | None = None,
    top_k: int = 5,
    limit: int | None = None,
    split: str = "all",
) -> dict:
    if split not in {"all", "dev", "test"}:
        raise ValueError(f"unknown split: {split}")

    selected_rows = (
        rows if split == "all" else [row for row in rows if row.get("split") == split]
    )
    if limit is not None:
        selected_rows = selected_rows[:limit]

    contexts_by_id = {}
    per_question = []
    token_scores = []
    correctness_scores = []
    faithfulness_scores = []
    abstention_scores = []
    deterministic_abstention_scores = []
    judge_available = judge_fn is not None

    for row in selected_rows:
        result = search_fn(row["question"], top_k) or {}
        contexts = result.get("contexts") or []
        predicted_answer = result.get("answer") or ""
        contexts_by_id[row["id"]] = contexts
        answerable = bool(row.get("answerable"))

        rank = None
        token_score = None
        if answerable:
            for index, context in enumerate(contexts[:top_k], 1):
                if is_relevant(context, row):
                    rank = index
                    break
            token_score = token_f1(predicted_answer, row["answer"])
            token_scores.append(token_score)

        deterministic_abstained = _looks_abstained(predicted_answer)
        judge = {
            "correctness": None,
            "faithfulness": None,
            "abstained": None,
            "reason": "",
        }
        if judge_available:
            judge = parse_judge_response(
                judge_fn(row, predicted_answer, contexts)
            )

        abstained = judge["abstained"]
        if abstained is None:
            abstained = deterministic_abstained

        if answerable:
            correctness = judge["correctness"]
            if abstained is True:
                correctness = 0.0
            faithfulness = judge["faithfulness"]
            if correctness is not None:
                correctness_scores.append(correctness)
            if faithfulness is not None:
                faithfulness_scores.append(faithfulness)
        else:
            correctness = 1.0 if abstained else 0.0
            faithfulness = None
            if judge_available:
                abstention_scores.append(1.0 if abstained else 0.0)
            deterministic_abstention_scores.append(
                1.0 if deterministic_abstained else 0.0
            )

        per_question.append({
            "id": row["id"],
            "question": row["question"],
            "gold_answer": row["answer"],
            "predicted_answer": predicted_answer,
            "contexts": contexts,
            "answerable": answerable,
            "category": row.get("category"),
            "split": row.get("split"),
            "sources": gold_sources(row),
            "retrieval_rank": rank,
            "hit_at_1": rank == 1 if answerable else None,
            "hit_at_k": rank is not None if answerable else None,
            "reciprocal_rank": (1.0 / rank if rank else 0.0) if answerable else None,
            "token_f1": token_score,
            "correctness": correctness,
            "faithfulness": faithfulness,
            "abstained": abstained,
            "deterministic_abstained": deterministic_abstained,
            "judge_reason": judge["reason"],
        })

    retrieval = compute_retrieval_metrics(selected_rows, contexts_by_id, k=top_k)
    answer = {
        "token_f1": _mean(token_scores) if token_scores else 0.0,
        "correctness": _mean(correctness_scores),
        "faithfulness": _mean(faithfulness_scores),
        "abstention_accuracy": _mean(abstention_scores),
        "abstention_accuracy_deterministic": (
            _mean(deterministic_abstention_scores)
            if deterministic_abstention_scores
            else 0.0
        ),
        "judge_count": len(correctness_scores),
        "n_answerable": sum(1 for item in per_question if item["answerable"]),
        "n_unanswerable": sum(
            1 for item in per_question if not item["answerable"]
        ),
        "token_f1_ci": bootstrap_ci(token_scores),
        "correctness_ci": bootstrap_ci(correctness_scores),
        "faithfulness_ci": bootstrap_ci(faithfulness_scores),
        "abstention_accuracy_ci": bootstrap_ci(abstention_scores),
        "abstention_accuracy_deterministic_ci": bootstrap_ci(
            deterministic_abstention_scores
        ),
    }
    return {
        "top_k": top_k,
        "split": split,
        "retrieval": retrieval,
        "answer": answer,
        "per_question": per_question,
    }
