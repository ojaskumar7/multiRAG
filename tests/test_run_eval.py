import json

from evals.run_eval import (
    build_arg_parser,
    format_summary,
    make_judge_fn,
    make_search_fn,
    save_results,
)


def test_arg_parser_defaults():
    args = build_arg_parser().parse_args([])

    assert args.dataset == "evals/dataset.jsonl"
    assert args.output == "evals/results/baseline.json"
    assert args.top_k == 5
    assert args.limit is None
    assert args.no_judge is False


def test_arg_parser_accepts_overrides():
    args = build_arg_parser().parse_args(
        ["--dataset", "x.jsonl", "--output", "y.json", "--top-k", "3", "--limit", "2", "--no-judge"]
    )

    assert args.dataset == "x.jsonl"
    assert args.output == "y.json"
    assert args.top_k == 3
    assert args.limit == 2
    assert args.no_judge is True


def test_save_results_creates_parent_and_writes_json(tmp_path):
    output = tmp_path / "nested" / "result.json"
    result = {"retrieval": {"hit_at_1": 1.0}}

    saved = save_results(result, output)

    assert saved == output
    assert json.loads(output.read_text()) == result


def test_save_results_serializes_numpy_scalars(tmp_path):
    import numpy as np

    output = tmp_path / "result.json"
    result = {"score": np.float32(0.5), "count": np.int64(2)}

    saved = save_results(result, output)

    assert json.loads(saved.read_text()) == {"score": 0.5, "count": 2}


def test_format_summary_includes_metrics():
    result = {
        "top_k": 5,
        "retrieval": {
            "n": 2,
            "k": 5,
            "hit_at_1": 0.5,
            "hit_at_k": 1.0,
            "mrr": 0.75,
        },
        "answer": {"token_f1": 0.4, "judge_score": 0.8, "judge_count": 2},
    }

    summary = format_summary(result)

    assert "2 questions" in summary
    assert "Hit@1=0.500" in summary
    assert "Hit@5=1.000" in summary
    assert "MRR=0.750" in summary
    assert "token_f1=0.400" in summary
    assert "judge=0.800 (n=2)" in summary


def test_format_summary_handles_missing_judge():
    result = {
        "top_k": 5,
        "retrieval": {"n": 1, "k": 5, "hit_at_1": 1.0, "hit_at_k": 1.0, "mrr": 1.0},
        "answer": {"token_f1": 1.0, "judge_score": None, "judge_count": 0},
    }

    assert "judge=n/a" in format_summary(result)


def test_make_judge_fn_calls_llm_with_prompt():
    class FakeLLM:
        def __init__(self):
            self.messages = None

        def invoke(self, messages):
            self.messages = messages
            return type("Response", (), {"content": '{"score": 1.0, "reason": "ok"}'})()

    llm = FakeLLM()
    judge = make_judge_fn(llm)

    response = judge("What?", "gold", "predicted")

    assert response == '{"score": 1.0, "reason": "ok"}'
    assert "What?" in llm.messages[0]
    assert "gold" in llm.messages[0]
    assert "predicted" in llm.messages[0]


def test_make_search_fn_passes_top_k():
    class FakeRAG:
        def search_with_context(self, question, top_k=None):
            return {"answer": question, "contexts": [], "top_k": top_k}

    search = make_search_fn(FakeRAG())

    assert search("Question?", 3)["top_k"] == 3
