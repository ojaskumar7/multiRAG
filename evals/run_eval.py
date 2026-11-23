import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from evals.harness import build_judge_prompt, load_dataset, run_evaluation


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run retrieval and answer evaluation for multiRAG."
    )
    parser.add_argument("--dataset", default="evals/dataset.jsonl")
    parser.add_argument("--output", default="evals/results/baseline.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--model", default=None)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--persist-dir", default=None)
    parser.add_argument("--data-dir", default=None)
    return parser


def make_search_fn(rag):
    def search(question: str, top_k: int) -> dict:
        return rag.search_with_context(question, top_k=top_k)

    return search


def make_judge_fn(llm):
    def judge(row: dict, predicted_answer: str, contexts: list[dict]) -> str:
        response = llm.invoke([
            build_judge_prompt(
                row["question"],
                row["answer"],
                predicted_answer,
                contexts,
                bool(row.get("answerable", True)),
            )
        ])
        return response.content

    return judge


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def save_results(result: dict, output: str | Path) -> Path:
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, default=_json_default),
        encoding="utf-8",
    )
    return output_path


def _format_value(value, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _format_ci(interval) -> str:
    if not interval:
        return "n/a"
    return f"[{interval[0]:.3f}, {interval[1]:.3f}]"


def format_summary(result: dict) -> str:
    retrieval = result["retrieval"]
    answer = result["answer"]
    split = result.get("split", "all")
    n_answerable = retrieval.get("n_answerable", retrieval.get("n", 0))
    n_unanswerable = retrieval.get("n_unanswerable", 0)
    total = n_answerable + n_unanswerable
    k = retrieval.get("k", result["top_k"])
    judge_count = answer.get("judge_count", 0)
    abstention_count = answer.get("n_unanswerable", n_unanswerable)

    return "\n".join([
        (
            f"Dataset: {total} questions (split={split}; "
            f"{n_answerable} answerable, {n_unanswerable} unanswerable) | "
            f"top_k={result['top_k']}"
        ),
        (
            f"Retrieval: Hit@1={_format_value(retrieval.get('hit_at_1'))}, "
            f"Hit@{k}={_format_value(retrieval.get('hit_at_k'))}, "
            f"MRR={_format_value(retrieval.get('mrr'))}, "
            f"Recall@{k}={_format_value(retrieval.get('recall_at_k'))}, "
            f"nDCG@{k}={_format_value(retrieval.get('ndcg_at_k'))}"
        ),
        (
            f"Answer: token_f1={_format_value(answer.get('token_f1'))}, "
            f"correctness={_format_value(answer.get('correctness'))} "
            f"(n={judge_count}), "
            f"faithfulness={_format_value(answer.get('faithfulness'))}, "
            f"abstention={_format_value(answer.get('abstention_accuracy'))} "
            f"(n={abstention_count}), "
            f"abstention_det={_format_value(answer.get('abstention_accuracy_deterministic'))}"
        ),
        (
            f"95% CI: Hit@1={_format_ci(retrieval.get('hit_at_1_ci'))}, "
            f"correctness={_format_ci(answer.get('correctness_ci'))}, "
            f"abstention={_format_ci(answer.get('abstention_accuracy_ci'))}"
        ),
    ])


def main(argv: list[str] | None = None) -> dict:
    args = build_arg_parser().parse_args(argv)
    rows = load_dataset(args.dataset)

    from src.search import RAGSearch

    rag = RAGSearch(
        persist_dir=args.persist_dir,
        llm_model=args.model,
        data_dir=args.data_dir,
    )

    judge_model = None
    judge_fn = None
    if not args.no_judge:
        judge_model = args.judge_model or rag.llm_model
        judge_llm = rag.llm
        if args.judge_model and args.judge_model != rag.llm_model:
            from langchain_ollama import ChatOllama

            judge_llm = ChatOllama(
                model=args.judge_model,
                temperature=0,
                num_predict=400,
                seed=42,
                reasoning=False,
            )
        judge_fn = make_judge_fn(judge_llm)

    result = run_evaluation(
        rows,
        make_search_fn(rag),
        judge_fn=judge_fn,
        top_k=args.top_k,
        limit=args.limit,
        split=args.split,
    )
    result["config"] = {
        "dataset": args.dataset,
        "model": rag.llm_model,
        "judge_model": judge_model,
        "top_k": args.top_k,
        "limit": args.limit,
        "split": args.split,
        "judge": not args.no_judge,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    output_path = save_results(result, args.output)
    print(format_summary(result))
    print(f"Results: {output_path}")
    return result


if __name__ == "__main__":
    main()
