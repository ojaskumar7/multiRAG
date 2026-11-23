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
    assert args.split == "all"
    assert args.judge_model is None


def test_arg_parser_accepts_overrides():
    args = build_arg_parser().parse_args(
        [
            "--dataset", "x.jsonl",
            "--output", "y.json",
            "--top-k", "3",
            "--limit", "2",
            "--no-judge",
            "--split", "test",
            "--judge-model", "other:1b",
        ]
    )

    assert args.dataset == "x.jsonl"
    assert args.output == "y.json"
    assert args.top_k == 3
    assert args.limit == 2
    assert args.no_judge is True
    assert args.split == "test"
    assert args.judge_model == "other:1b"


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
        "split": "test",
        "retrieval": {
            "n": 15,
            "n_answerable": 15,
            "n_unanswerable": 15,
            "k": 5,
            "hit_at_1": 0.8,
            "hit_at_k": 1.0,
            "mrr": 0.9,
            "recall_at_k": 0.95,
            "ndcg_at_k": 0.92,
            "hit_at_1_ci": [0.6, 0.93],
            "correctness_ci": None,
        },
        "answer": {
            "token_f1": 0.4,
            "correctness": 0.8,
            "faithfulness": 0.7,
            "abstention_accuracy": 0.9,
            "abstention_accuracy_deterministic": 1.0,
            "judge_count": 15,
            "n_answerable": 15,
            "n_unanswerable": 15,
            "correctness_ci": [0.6, 0.95],
            "faithfulness_ci": [0.5, 0.9],
            "abstention_accuracy_ci": [0.7, 1.0],
        },
    }

    summary = format_summary(result)

    assert "split=test" in summary
    assert "15 answerable, 15 unanswerable" in summary
    assert "Hit@1=0.800" in summary
    assert "Hit@5=1.000" in summary
    assert "MRR=0.900" in summary
    assert "Recall@5=0.950" in summary
    assert "nDCG@5=0.920" in summary
    assert "token_f1=0.400" in summary
    assert "correctness=0.800 (n=15)" in summary
    assert "faithfulness=0.700" in summary
    assert "abstention=0.900 (n=15)" in summary
    assert "abstention_det=1.000" in summary
    assert "95% CI" in summary
    assert "[0.600, 0.930]" in summary
    assert "[0.600, 0.950]" in summary


def test_format_summary_handles_missing_judge():
    result = {
        "top_k": 5,
        "split": "dev",
        "retrieval": {
            "n": 30,
            "n_answerable": 30,
            "n_unanswerable": 0,
            "k": 5,
            "hit_at_1": 1.0,
            "hit_at_k": 1.0,
            "mrr": 1.0,
            "recall_at_k": 1.0,
            "ndcg_at_k": 1.0,
        },
        "answer": {
            "token_f1": 1.0,
            "correctness": None,
            "faithfulness": None,
            "abstention_accuracy": None,
            "abstention_accuracy_deterministic": 0.0,
            "judge_count": 0,
            "n_answerable": 30,
            "n_unanswerable": 0,
        },
    }

    summary = format_summary(result)

    assert "correctness=n/a" in summary
    assert "faithfulness=n/a" in summary
    assert "abstention=n/a" in summary
    assert "abstention_det=0.000" in summary


def test_make_judge_fn_calls_llm_with_prompt():
    class FakeLLM:
        def __init__(self):
            self.messages = None

        def invoke(self, messages):
            self.messages = messages
            return type(
                "Response",
                (),
                {"content": '{"correctness": 1.0, "faithfulness": 1.0, "abstained": false}'},
            )()

    llm = FakeLLM()
    judge = make_judge_fn(llm)
    row = {"question": "What?", "answer": "gold", "answerable": True}
    contexts = [{"text": "context text", "source": "data/pdf/a.pdf", "page": 1}]

    response = judge(row, "predicted", contexts)

    assert response == '{"correctness": 1.0, "faithfulness": 1.0, "abstained": false}'
    assert "What?" in llm.messages[0]
    assert "gold" in llm.messages[0]
    assert "predicted" in llm.messages[0]
    assert "context text" in llm.messages[0]


def test_make_judge_fn_marks_unanswerable_rows():
    class FakeLLM:
        def invoke(self, messages):
            self.messages = messages
            return type("Response", (), {"content": "{}"})()

    llm = FakeLLM()
    judge = make_judge_fn(llm)
    row = {"question": "What?", "answer": "Not answerable.", "answerable": False}

    judge(row, "Paris", [])

    assert "unanswerable" in llm.messages[0].lower()


def test_make_search_fn_passes_top_k():
    class FakeRAG:
        def search_with_context(self, question, top_k=None):
            return {"answer": question, "contexts": [], "top_k": top_k}

    search = make_search_fn(FakeRAG())

    assert search("Question?", 3)["top_k"] == 3
