import json
from pathlib import Path

import pytest

from evals.harness import (
    build_judge_prompt,
    compute_retrieval_metrics,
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
        },
        {
            "id": "q2",
            "question": "Question two?",
            "answer": "gamma",
            "source": "data/text_files/b.txt",
            "page": None,
            "file_type": "txt",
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
    del rows[0]["source"]
    path = write_jsonl(tmp_path / "dataset.jsonl", rows)

    with pytest.raises(ValueError, match="source"):
        load_dataset(path)


def test_load_dataset_rejects_duplicate_ids(tmp_path, sample_rows):
    rows = [sample_rows[0], dict(sample_rows[1], id="q1")]
    path = write_jsonl(tmp_path / "dataset.jsonl", rows)

    with pytest.raises(ValueError, match="duplicate"):
        load_dataset(path)


def test_is_relevant_matches_relative_and_absolute_sources():
    row = {"source": "data/pdf/a.pdf", "page": 1}
    context = {"source": str(Path("data/pdf/a.pdf").resolve()), "page": 1}

    assert is_relevant(context, row)
    assert not is_relevant({**context, "page": 2}, row)


def test_is_relevant_ignores_page_when_gold_page_is_none():
    row = {"source": "data/text_files/b.txt", "page": None}
    context = {"source": str(Path("data/text_files/b.txt").resolve()), "page": None}

    assert is_relevant(context, row)


def test_compute_retrieval_metrics(sample_rows):
    contexts_by_id = {
        "q1": [
            {"source": "data/pdf/other.pdf", "page": 9},
            {"source": str(Path("data/pdf/a.pdf").resolve()), "page": 1},
        ],
        "q2": [
            {"source": str(Path("data/text_files/b.txt").resolve()), "page": None},
        ],
    }

    metrics = compute_retrieval_metrics(sample_rows, contexts_by_id, k=5)

    assert metrics["n"] == 2
    assert metrics["hit_at_1"] == pytest.approx(0.5)
    assert metrics["hit_at_k"] == pytest.approx(1.0)
    assert metrics["mrr"] == pytest.approx(0.75)


def test_token_f1_scores_lexical_overlap():
    assert token_f1("Alpha, beta!", "alpha beta") == pytest.approx(1.0)
    assert token_f1("alpha beta", "gamma delta") == pytest.approx(0.0)
    assert token_f1("alpha beta", "alpha gamma") == pytest.approx(0.5)
    assert token_f1("", "alpha") == pytest.approx(0.0)


def test_parse_judge_response_accepts_json_and_code_fences():
    assert parse_judge_response('{"score": 0.8, "reason": "good"}') == {
        "score": 0.8,
        "reason": "good",
    }
    assert parse_judge_response('```json\n{"score": 0.5, "reason": "ok"}\n```') == {
        "score": 0.5,
        "reason": "ok",
    }


def test_parse_judge_response_falls_back_to_score_text():
    parsed = parse_judge_response("Score: 0.7")

    assert parsed["score"] == pytest.approx(0.7)


def test_parse_judge_response_returns_none_for_unscored_text():
    assert parse_judge_response("no score here")["score"] is None


def test_build_judge_prompt_includes_question_and_answers():
    prompt = build_judge_prompt("What?", "gold answer", "predicted answer")

    assert "What?" in prompt
    assert "gold answer" in prompt
    assert "predicted answer" in prompt
    assert "JSON" in prompt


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
        return {
            "answer": "gamma",
            "contexts": [
                {"source": str(Path("data/text_files/b.txt").resolve()), "page": None},
            ],
        }

    def fake_judge(question, gold_answer, predicted_answer):
        if question == "Question one?":
            return '{"score": 1.0, "reason": "ok"}'
        return '{"score": 0.5, "reason": "partial"}'

    result = run_evaluation(
        sample_rows, fake_search, judge_fn=fake_judge, top_k=2
    )

    assert result["retrieval"]["hit_at_1"] == pytest.approx(0.5)
    assert result["retrieval"]["hit_at_k"] == pytest.approx(1.0)
    assert result["answer"]["token_f1"] == pytest.approx(1.0)
    assert result["answer"]["judge_score"] == pytest.approx(0.75)
    assert len(result["per_question"]) == 2
    assert result["per_question"][0]["retrieval_rank"] == 2
    assert result["per_question"][0]["judge_reason"] == "ok"


def test_run_evaluation_without_judge(sample_rows):
    def fake_search(question, top_k):
        return {"answer": "alpha beta", "contexts": []}

    result = run_evaluation(sample_rows, fake_search, top_k=2)

    assert result["answer"]["judge_score"] is None
    assert result["answer"]["judge_count"] == 0


def test_run_evaluation_respects_limit(sample_rows):
    def fake_search(question, top_k):
        return {"answer": "alpha beta", "contexts": []}

    result = run_evaluation(sample_rows, fake_search, top_k=2, limit=1)

    assert len(result["per_question"]) == 1
    assert result["retrieval"]["n"] == 1
