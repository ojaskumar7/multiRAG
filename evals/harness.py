import json
import re
from collections import Counter
from pathlib import Path
from typing import Callable


REQUIRED_FIELDS = {"id", "question", "answer", "source", "page", "file_type"}
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def load_dataset(path: str | Path) -> list[dict]:
    dataset_path = Path(path)
    rows = []
    for line_number, line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = REQUIRED_FIELDS - set(row)
        if missing:
            fields = ", ".join(sorted(missing))
            raise ValueError(f"line {line_number} missing required field(s): {fields}")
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


def is_relevant(context: dict, row: dict) -> bool:
    if _normalize_source(_context_value(context, "source")) != _normalize_source(row.get("source")):
        return False
    gold_page = row.get("page")
    if gold_page is None:
        return True
    return _context_value(context, "page") == gold_page


def compute_retrieval_metrics(rows: list[dict], contexts_by_id: dict, k: int = 5) -> dict:
    hit_at_1 = 0
    hit_at_k = 0
    reciprocal_rank = 0.0

    for row in rows:
        contexts = (contexts_by_id.get(row["id"]) or [])[:k]
        rank = None
        for index, context in enumerate(contexts, 1):
            if is_relevant(context, row):
                rank = index
                break
        if rank == 1:
            hit_at_1 += 1
        if rank is not None:
            hit_at_k += 1
            reciprocal_rank += 1.0 / rank

    n = len(rows)
    return {
        "n": n,
        "k": k,
        "hit_at_1": hit_at_1 / n if n else 0.0,
        "hit_at_k": hit_at_k / n if n else 0.0,
        "mrr": reciprocal_rank / n if n else 0.0,
        "hit_at_1_count": hit_at_1,
        "hit_at_k_count": hit_at_k,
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


def parse_judge_response(text: str | None) -> dict:
    raw = (text or "").strip()
    match = re.search(r"\{.*\}", raw, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            try:
                score = float(data["score"])
            except (KeyError, TypeError, ValueError):
                score = None
            if score is not None:
                return {
                    "score": max(0.0, min(1.0, score)),
                    "reason": str(data.get("reason", "")),
                }

    match = re.search(r"score\s*[:=]\s*([0-9]*\.?[0-9]+)", raw, re.I)
    if match:
        return {
            "score": max(0.0, min(1.0, float(match.group(1)))),
            "reason": raw,
        }

    return {"score": None, "reason": raw}


def build_judge_prompt(question: str, gold_answer: str, predicted_answer: str) -> str:
    return f"""You are grading a retrieval-augmented generation answer.

Question: {question}
Reference answer: {gold_answer}
Predicted answer: {predicted_answer}

Score the predicted answer from 0.0 to 1.0 based on factual correctness and
coverage of the reference answer. Return ONLY a JSON object with the keys
"score" and "reason". Example: {{"score": 0.8, "reason": "Mostly correct"}}
JSON:"""


def run_evaluation(
    rows: list[dict],
    search_fn: Callable[[str, int], dict],
    judge_fn: Callable[[str, str, str], str] | None = None,
    top_k: int = 5,
    limit: int | None = None,
) -> dict:
    selected_rows = rows[:limit] if limit is not None else rows
    contexts_by_id = {}
    per_question = []
    token_scores = []
    judge_scores = []

    for row in selected_rows:
        result = search_fn(row["question"], top_k) or {}
        contexts = result.get("contexts") or []
        predicted_answer = result.get("answer") or ""
        contexts_by_id[row["id"]] = contexts

        rank = None
        for index, context in enumerate(contexts[:top_k], 1):
            if is_relevant(context, row):
                rank = index
                break

        score = token_f1(predicted_answer, row["answer"])
        token_scores.append(score)

        judge = {"score": None, "reason": ""}
        if judge_fn is not None:
            judge = parse_judge_response(
                judge_fn(row["question"], row["answer"], predicted_answer)
            )
            if judge["score"] is not None:
                judge_scores.append(judge["score"])

        per_question.append({
            "id": row["id"],
            "question": row["question"],
            "gold_answer": row["answer"],
            "predicted_answer": predicted_answer,
            "contexts": contexts,
            "retrieval_rank": rank,
            "hit_at_1": rank == 1,
            "hit_at_k": rank is not None,
            "reciprocal_rank": 1.0 / rank if rank else 0.0,
            "token_f1": score,
            "judge_score": judge["score"],
            "judge_reason": judge["reason"],
        })

    retrieval = compute_retrieval_metrics(selected_rows, contexts_by_id, k=top_k)
    answer = {
        "token_f1": sum(token_scores) / len(token_scores) if token_scores else 0.0,
        "judge_score": sum(judge_scores) / len(judge_scores) if judge_scores else None,
        "judge_count": len(judge_scores),
    }
    return {
        "top_k": top_k,
        "retrieval": retrieval,
        "answer": answer,
        "per_question": per_question,
    }
