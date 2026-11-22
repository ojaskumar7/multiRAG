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
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--model", default=None)
    parser.add_argument("--persist-dir", default=None)
    parser.add_argument("--data-dir", default=None)
    return parser


def make_search_fn(rag):
    def search(question: str, top_k: int) -> dict:
        return rag.search_with_context(question, top_k=top_k)

    return search


def make_judge_fn(llm):
    def judge(question: str, gold_answer: str, predicted_answer: str) -> str:
        response = llm.invoke([
            build_judge_prompt(question, gold_answer, predicted_answer)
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


def format_summary(result: dict) -> str:
    retrieval = result["retrieval"]
    answer = result["answer"]
    if answer["judge_score"] is None:
        judge = "n/a"
    else:
        judge = f"{answer['judge_score']:.3f} (n={answer['judge_count']})"
    return (
        f"Dataset: {retrieval['n']} questions | top_k={result['top_k']}\n"
        f"Retrieval: Hit@1={retrieval['hit_at_1']:.3f}, "
        f"Hit@{retrieval['k']}={retrieval['hit_at_k']:.3f}, "
        f"MRR={retrieval['mrr']:.3f}\n"
        f"Answer: token_f1={answer['token_f1']:.3f}, judge={judge}"
    )


def main(argv: list[str] | None = None) -> dict:
    args = build_arg_parser().parse_args(argv)
    rows = load_dataset(args.dataset)

    from src.search import RAGSearch

    rag = RAGSearch(
        persist_dir=args.persist_dir,
        llm_model=args.model,
        data_dir=args.data_dir,
    )
    judge_fn = None if args.no_judge else make_judge_fn(rag.llm)
    result = run_evaluation(
        rows,
        make_search_fn(rag),
        judge_fn=judge_fn,
        top_k=args.top_k,
        limit=args.limit,
    )
    result["config"] = {
        "dataset": args.dataset,
        "model": rag.llm_model,
        "top_k": args.top_k,
        "limit": args.limit,
        "judge": not args.no_judge,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    output_path = save_results(result, args.output)
    print(format_summary(result))
    print(f"Results: {output_path}")
    return result


if __name__ == "__main__":
    main()
