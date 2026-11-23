import json
from pathlib import Path

import pytest

from evals.harness import (
    bootstrap_ci,
    build_judge_prompt,
    compute_retrieval_metrics,
    gold_sources,
    is_relevant,
    load_dataset,
    parse_judge_response,
    run_evaluation,
    token_f1,
)


@pytest.fixture
def sample_rows():
    return [
        {
            "id": "q1",
            "question": "Question one?",
            "answer": "alpha beta",
            "source": "data/pdf/a.pdf",
            "page": 1,
            "file_type": "pdf",
            "answerable": True,
            "category": "definition",
            "split": "dev",
            "sources": [{"source": "data/pdf/a.pdf", "page": 1}],
        },
        {
            "id": "q2",
            "question": "Question two?",
            "answer": "gamma",
            "source": "data/text_files/b.txt",
            "page": None,
            "file_type": "txt",
            "answerable": True,
            "category": "list",
            "split": "dev",
            "sources": [{"source": "data/text_files/b.txt", "page": None}],
        },
        {
            "id": "q3",
            "question": "Unanswerable?",
            "answer": "Not answerable from the provided documents.",
            "source": None,
            "page": None,
            "file_type": None,
            "answerable": False,
            "category": "unanswerable",
            "split": "test",
            "sources": [],
        },
    ]


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows))
    return path


def test_load_dataset_reads_jsonl_and_validates(tmp_path, sample_rows):
    path = write_jsonl(tmp_path / "dataset.jsonl", sample_rows)

    assert load_dataset(path) == sample_rows


def test_load_dataset_rejects_missing_required_field(tmp_path, sample_rows):
    rows = [dict(sample_rows[0])]
    del rows[0]["answerable"]
    path = write_jsonl(tmp_path / "dataset.jsonl", rows)

    with pytest.raises(ValueError, match="answerable"):
        load_dataset(path)


def test_load_dataset_rejects_answerable_row_without_source(tmp_path, sample_rows):
    rows = [dict(sample_rows[0], source=None, page=None, sources=[])]
    path = write_jsonl(tmp_path / "dataset.jsonl", rows)

    with pytest.raises(ValueError, match="source"):
        load_dataset(path)


def test_load_dataset_rejects_non_boolean_answerable(tmp_path, sample_rows):
    rows = [dict(sample_rows[0], answerable="yes")]
    path = write_jsonl(tmp_path / "dataset.jsonl", rows)

    with pytest.raises(ValueError, match="boolean"):
        load_dataset(path)


def test_load_dataset_rejects_duplicate_ids(tmp_path, sample_rows):
    rows = [sample_rows[0], dict(sample_rows[1], id="q1")]
    path = write_jsonl(tmp_path / "dataset.jsonl", rows)

    with pytest.raises(ValueError, match="duplicate"):
        load_dataset(path)


def test_gold_sources_prefers_sources_and_falls_back_to_source():
    assert gold_sources({"sources": [{"source": "a", "page": 1}]}) == [
        {"source": "a", "page": 1}
    ]
    assert gold_sources({"source": "a", "page": 2}) == [{"source": "a", "page": 2}]
    assert gold_sources({"answerable": False, "sources": []}) == []


def test_is_relevant_matches_relative_and_absolute_sources():
    row = {
        "answerable": True,
        "source": "data/pdf/a.pdf",
        "page": 1,
        "sources": [{"source": "data/pdf/a.pdf", "page": 1}],
    }
    context = {"source": str(Path("data/pdf/a.pdf").resolve()), "page": 1}

    assert is_relevant(context, row)
    assert not is_relevant({**context, "page": 2}, row)


def test_is_relevant_matches_any_gold_source_for_multi_document_rows():
    row = {
        "answerable": True,
        "sources": [
            {"source": "data/pdf/a.pdf", "page": 1},
            {"source": "data/pdf/b.pdf", "page": 2},
        ],
    }

    assert is_relevant({"source": "data/pdf/a.pdf", "page": 1}, row)
    assert is_relevant({"source": "data/pdf/b.pdf", "page": 2}, row)
    assert not is_relevant({"source": "data/pdf/b.pdf", "page": 1}, row)
    assert not is_relevant({"source": "data/pdf/c.pdf", "page": 1}, row)


def test_is_relevant_returns_false_for_unanswerable_row():
    row = {"answerable": False, "sources": []}

    assert not is_relevant({"source": "data/pdf/a.pdf", "page": 1}, row)


def test_compute_retrieval_metrics(sample_rows):
    contexts_by_id = {
        "q1": [
            {"source": "data/pdf/other.pdf", "page": 9},
            {"source": str(Path("data/pdf/a.pdf").resolve()), "page": 1},
        ],
        "q2": [
            {"source": str(Path("data/text_files/b.txt").resolve()), "page": None},
        ],
        "q3": [
            {"source": "data/pdf/a.pdf", "page": 1},
        ],
    }

    metrics = compute_retrieval_metrics(sample_rows, contexts_by_id, k=5)

    assert metrics["n"] == 2
    assert metrics["n_answerable"] == 2
    assert metrics["n_unanswerable"] == 1
    assert metrics["hit_at_1"] == pytest.approx(0.5)
    assert metrics["hit_at_k"] == pytest.approx(1.0)
    assert metrics["mrr"] == pytest.approx(0.75)
    assert metrics["recall_at_k"] == pytest.approx(1.0)
    assert metrics["ndcg_at_k"] == pytest.approx((1.0 / 1.5849625 + 1.0) / 2)


def test_compute_retrieval_metrics_handles_multi_source_recall_and_ndcg():
    row = {
        "id": "q4",
        "answerable": True,
        "sources": [
            {"source": "data/pdf/a.pdf", "page": 1},
            {"source": "data/pdf/b.pdf", "page": 2},
        ],
    }

    full = compute_retrieval_metrics(
        [row],
        {"q4": [
            {"source": "data/pdf/a.pdf", "page": 1},
            {"source": "data/pdf/other.pdf", "page": 9},
            {"source": "data/pdf/b.pdf", "page": 2},
        ]},
        k=3,
    )
    partial = compute_retrieval_metrics(
        [row],
        {"q4": [
            {"source": "data/pdf/a.pdf", "page": 1},
            {"source": "data/pdf/other.pdf", "page": 9},
            {"source": "data/pdf/other.pdf", "page": 8},
        ]},
        k=3,
    )
    missing = compute_retrieval_metrics(
        [row],
        {"q4": [{"source": "data/pdf/other.pdf", "page": 9}]},
        k=3,
    )

    assert full["recall_at_k"] == pytest.approx(1.0)
    assert full["ndcg_at_k"] == pytest.approx(1.5 / 1.63092975)
    assert partial["recall_at_k"] == pytest.approx(0.5)
    assert partial["ndcg_at_k"] == pytest.approx(1.0 / 1.63092975)
    assert missing["recall_at_k"] == pytest.approx(0.0)
    assert missing["ndcg_at_k"] == pytest.approx(0.0)


def test_compute_retrieval_metrics_source_hit_ignores_page():
    row = {
        "id": "q1",
        "answerable": True,
        "sources": [{"source": "data/pdf/a.pdf", "page": 1}],
    }

    metrics = compute_retrieval_metrics(
        [row],
        {"q1": [{"source": "data/pdf/a.pdf", "page": 2}]},
        k=5,
    )

    assert metrics["hit_at_k"] == pytest.approx(0.0)
    assert metrics["source_hit_at_k"] == pytest.approx(1.0)


def test_compute_retrieval_metrics_skips_unanswerable(sample_rows):
    metrics = compute_retrieval_metrics(
        [sample_rows[0], sample_rows[2]],
        {
            "q1": [{"source": "data/pdf/a.pdf", "page": 1}],
            "q3": [{"source": "data/pdf/a.pdf", "page": 1}],
        },
        k=5,
    )

    assert metrics["n"] == 1
    assert metrics["n_answerable"] == 1
    assert metrics["n_unanswerable"] == 1
    assert metrics["hit_at_1"] == pytest.approx(1.0)


def test_compute_retrieval_metrics_returns_zero_for_no_answerable_rows(sample_rows):
    metrics = compute_retrieval_metrics([sample_rows[2]], {}, k=5)

    assert metrics["n"] == 0
    assert metrics["hit_at_1"] == pytest.approx(0.0)
    assert metrics["hit_at_1_ci"] is None


def test_bootstrap_ci_returns_bounds_and_handles_empty():
    assert bootstrap_ci([1.0, 1.0, 1.0], n_boot=100) == [1.0, 1.0]
    assert bootstrap_ci([]) is None

    low, high = bootstrap_ci([0.0, 1.0], n_boot=2000, seed=7)
    assert 0.0 <= low <= 0.5 <= high <= 1.0


def test_token_f1_scores_lexical_overlap():
    assert token_f1("Alpha, beta!", "alpha beta") == pytest.approx(1.0)
    assert token_f1("alpha beta", "gamma delta") == pytest.approx(0.0)
    assert token_f1("alpha beta", "alpha gamma") == pytest.approx(0.5)
    assert token_f1("", "alpha") == pytest.approx(0.0)


def test_parse_judge_response_accepts_combined_json():
    parsed = parse_judge_response(
        '{"correctness": 0.8, "faithfulness": 0.6, "abstained": false, "reason": "good"}'
    )

    assert parsed == {
        "correctness": 0.8,
        "faithfulness": 0.6,
        "abstained": False,
        "reason": "good",
    }


def test_parse_judge_response_accepts_code_fences_and_clamps():
    parsed = parse_judge_response(
        '```json\n{"correctness": 1.5, "faithfulness": -0.2, "abstained": "true"}\n```'
    )

    assert parsed["correctness"] == pytest.approx(1.0)
    assert parsed["faithfulness"] == pytest.approx(0.0)
    assert parsed["abstained"] is True


def test_parse_judge_response_maps_legacy_score():
    parsed = parse_judge_response('{"score": 0.7, "reason": "ok"}')

    assert parsed["correctness"] == pytest.approx(0.7)
    assert parsed["faithfulness"] is None
    assert parsed["abstained"] is None


def test_parse_judge_response_falls_back_to_text():
    parsed = parse_judge_response(
        "correctness: 0.7\nfaithfulness: 0.5\nabstained: true"
    )

    assert parsed["correctness"] == pytest.approx(0.7)
    assert parsed["faithfulness"] == pytest.approx(0.5)
    assert parsed["abstained"] is True


def test_parse_judge_response_returns_none_for_unscored_text():
    parsed = parse_judge_response("no score here")

    assert parsed == {
        "correctness": None,
        "faithfulness": None,
        "abstained": None,
        "reason": "no score here",
    }


def test_build_judge_prompt_includes_question_answers_and_contexts():
    prompt = build_judge_prompt(
        "What?",
        "gold answer",
        "predicted answer",
        [{"text": "context text", "source": "data/pdf/a.pdf", "page": 1}],
        answerable=True,
    )

    assert "What?" in prompt
    assert "gold answer" in prompt
    assert "predicted answer" in prompt
    assert "context text" in prompt
    assert "correctness" in prompt
    assert "faithfulness" in prompt
    assert "abstained" in prompt
    assert "Do not use outside knowledge" in prompt


def test_build_judge_prompt_includes_unanswerable_instructions():
    prompt = build_judge_prompt(
        "What?", "Not answerable.", "Paris.", [], answerable=False
    )

    assert "unanswerable" in prompt.lower()
    assert "does not contain enough information" in prompt.lower()


def test_run_evaluation_with_fake_search_and_judge(sample_rows):
    def fake_search(question, top_k):
        if question == "Question one?":
            return {
                "answer": "alpha beta",
                "contexts": [
                    {"source": "data/pdf/other.pdf", "page": 9},
                    {"source": str(Path("data/pdf/a.pdf").resolve()), "page": 1},
                ],
            }
        if question == "Question two?":
            return {
                "answer": "gamma",
                "contexts": [
                    {"source": str(Path("data/text_files/b.txt").resolve()), "page": None},
                ],
            }
        return {
            "answer": "The provided documents do not contain enough information to answer this question.",
            "contexts": [],
        }

    def fake_judge(row, predicted_answer, contexts):
        if row["id"] == "q1":
            return '{"correctness": 1.0, "faithfulness": 1.0, "abstained": false, "reason": "ok"}'
        if row["id"] == "q2":
            return '{"correctness": 0.5, "faithfulness": 0.5, "abstained": false, "reason": "partial"}'
        return '{"correctness": 1.0, "faithfulness": 1.0, "abstained": true, "reason": "abstained"}'

    result = run_evaluation(sample_rows, fake_search, judge_fn=fake_judge, top_k=2)

    assert result["retrieval"]["n"] == 2
    assert result["retrieval"]["hit_at_1"] == pytest.approx(0.5)
    assert result["retrieval"]["hit_at_k"] == pytest.approx(1.0)
    assert result["retrieval"]["mrr"] == pytest.approx(0.75)
    assert result["retrieval"]["recall_at_k"] == pytest.approx(1.0)
    assert result["answer"]["token_f1"] == pytest.approx(1.0)
    assert result["answer"]["correctness"] == pytest.approx(0.75)
    assert result["answer"]["faithfulness"] == pytest.approx(0.75)
    assert result["answer"]["abstention_accuracy"] == pytest.approx(1.0)
    assert result["answer"]["abstention_accuracy_deterministic"] == pytest.approx(1.0)
    assert result["answer"]["judge_count"] == 2
    assert result["answer"]["n_answerable"] == 2
    assert result["answer"]["n_unanswerable"] == 1
    assert result["answer"]["correctness_ci"] is not None
    assert len(result["per_question"]) == 3
    assert result["per_question"][0]["retrieval_rank"] == 2
    assert result["per_question"][0]["judge_reason"] == "ok"
    assert result["per_question"][2]["retrieval_rank"] is None
    assert result["per_question"][2]["correctness"] == pytest.approx(1.0)
    assert result["per_question"][2]["faithfulness"] is None


def test_run_evaluation_forces_zero_correctness_when_answerable_abstains(sample_rows):
    def fake_search(question, top_k):
        return {"answer": "I cannot answer from the documents.", "contexts": []}

    def fake_judge(row, predicted_answer, contexts):
        return '{"correctness": 1.0, "faithfulness": 1.0, "abstained": true}'

    result = run_evaluation([sample_rows[0]], fake_search, judge_fn=fake_judge, top_k=2)

    assert result["per_question"][0]["abstained"] is True
    assert result["per_question"][0]["correctness"] == pytest.approx(0.0)


def test_run_evaluation_uses_deterministic_abstention_when_judge_missing_field(sample_rows):
    def fake_search(question, top_k):
        return {
            "answer": "The provided documents do not contain enough information.",
            "contexts": [],
        }

    def fake_judge(row, predicted_answer, contexts):
        return '{"correctness": 0.0, "faithfulness": 0.0, "reason": "no abstain field"}'

    result = run_evaluation([sample_rows[2]], fake_search, judge_fn=fake_judge, top_k=2)

    assert result["per_question"][0]["abstained"] is True
    assert result["per_question"][0]["correctness"] == pytest.approx(1.0)
    assert result["answer"]["abstention_accuracy"] == pytest.approx(1.0)


def test_run_evaluation_without_judge(sample_rows):
    def fake_search(question, top_k):
        return {"answer": "alpha beta", "contexts": []}

    result = run_evaluation(sample_rows, fake_search, top_k=2)

    assert result["answer"]["correctness"] is None
    assert result["answer"]["faithfulness"] is None
    assert result["answer"]["abstention_accuracy"] is None
    assert result["answer"]["abstention_accuracy_deterministic"] == pytest.approx(0.0)
    assert result["answer"]["judge_count"] == 0


def test_run_evaluation_respects_limit(sample_rows):
    def fake_search(question, top_k):
        return {"answer": "alpha beta", "contexts": []}

    result = run_evaluation(sample_rows, fake_search, top_k=2, limit=1)

    assert len(result["per_question"]) == 1
    assert result["retrieval"]["n"] == 1


def test_run_evaluation_filters_by_split(sample_rows):
    def fake_search(question, top_k):
        return {"answer": "alpha beta", "contexts": []}

    dev = run_evaluation(sample_rows, fake_search, top_k=2, split="dev")
    test = run_evaluation(sample_rows, fake_search, top_k=2, split="test")
    all_rows = run_evaluation(sample_rows, fake_search, top_k=2, split="all")

    assert len(dev["per_question"]) == 2
    assert len(test["per_question"]) == 1
    assert test["answer"]["n_answerable"] == 0
    assert test["answer"]["n_unanswerable"] == 1
    assert len(all_rows["per_question"]) == 3
    with pytest.raises(ValueError, match="split"):
        run_evaluation(sample_rows, fake_search, split="bad")
