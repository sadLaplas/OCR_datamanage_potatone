from __future__ import annotations

from pathlib import Path

from .answer_candidates import (
    MAX_CANDIDATES, MAX_CANDIDATE_CHARS, AnswerSource, load_answer_source, read_answer_json, save_answer_json,
)
from .answer_ranking import MIN_COVERAGE, OVERLAP_LIMIT, WEIGHTS, overlap_length, prepare_question, rank_candidates, select_answers
from .question_answering import question_candidates
from .search import build_search_index, resolve_reference
from .search_corpus import valid_id
from .sentence_spans import has_content
from .tfidf_search import SearchError


def span_key(row: dict) -> tuple:
    return row["block_id"], row["start_char"], row["end_char"]


def load_questions(source: AnswerSource, annotations: Path) -> tuple[str, list[dict]]:
    data = read_answer_json(annotations)
    dataset, questions = data.get("dataset"), data.get("questions")
    if not valid_id(dataset) or not isinstance(questions, list) or not questions:
        raise SearchError("В разметке нужны название набора и список вопросов.")
    records, ids, texts, split_cases = [], set(), set(), set()
    for row in questions:
        if not isinstance(row, dict):
            raise SearchError("Неверная запись вопроса.")
        qid, question = row.get("question_id"), row.get("question")
        kind, split = row.get("category"), row.get("split")
        answerable, gold = row.get("answerable"), row.get("gold_answers")
        if not all(valid_id(value) for value in (qid, question, kind)) or split not in ("dev", "test"):
            raise SearchError("Неверный идентификатор, текст или часть набора вопросов.")
        prepared = prepare_question(question)
        if qid in ids or prepared.search_tokens in texts:
            raise SearchError(f"Вопрос повторяется: {qid}.")
        if type(answerable) is not bool or not isinstance(gold, list) or bool(gold) != answerable:
            raise SearchError(f"Неверная разметка ответа: {qid}.")
        seen_spans, spans = set(), []
        for item in gold:
            if not isinstance(item, dict) or not valid_id(item.get("block_id")) or item["block_id"] not in source.blocks:
                raise SearchError(f"Неизвестный блок ответа: {qid}.")
            block = source.blocks[item["block_id"]]
            start, end = item.get("start_char"), item.get("end_char")
            if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(block["text"])
                    or item.get("text") != block["text"][start:end] or not item["text"].strip()):
                raise SearchError(f"Текст или границы ответа не совпали с источником: {qid}.")
            key = span_key(item)
            if key in seen_spans:
                raise SearchError(f"Диапазон ответа повторяется: {qid}.")
            seen_spans.add(key)
            spans.append({key: item[key] for key in ("block_id", "start_char", "end_char", "text")})
        ids.add(qid)
        texts.add(prepared.search_tokens)
        split_cases.add((split, answerable))
        records.append({"question_id": qid, "question": question, "category": kind, "split": split,
                        "answerable": answerable, "gold_answers": spans})
    if split_cases != {("dev", True), ("dev", False), ("test", True), ("test", False)}:
        raise SearchError("В dev и test нужны вопросы с ответом и без ответа.")
    return dataset, records


def covers(candidate: dict, gold: dict) -> bool:
    return (candidate["block_id"] == gold["block_id"]
            and candidate["start_char"] <= gold["start_char"]
            and candidate["end_char"] >= gold["end_char"])


def covers_any(candidates: list[dict], gold: list[dict]) -> bool:
    return any(covers(row, span) for row in candidates for span in gold)


def span_f1(candidate: dict, gold: dict) -> float:
    common = overlap_length(candidate, gold)
    if not common:
        return 0.0
    # Это та же формула F1: удвоенное пересечение делим на сумму длин.
    return 2 * common / (candidate["end_char"] - candidate["start_char"] + gold["end_char"] - gold["start_char"])


def measure_answer(answers: list[dict], gold: list[dict]) -> dict:
    first = answers[0] if answers else None
    rank = next((i for i, row in enumerate(answers[:3], 1) if covers_any([row], gold)), None)
    return {
        "first_relevant_rank": rank,
        "hit_at_1": rank == 1, "hit_at_3": rank is not None, "rr_at_3": 1 / rank if rank else 0.0,
        "exact_span_match": first is not None and any(span_key(first) == span_key(span) for span in gold),
        "span_f1": max((span_f1(first, span) for span in gold), default=0.0) if first else 0.0,
        "empty": not answers,
    }


def observed_failure(
    gold: list[dict], extraction: list[dict], ranked: list[dict], full: list[dict],
    found_block: bool, found_span: bool,
) -> str | None:
    if not gold:
        return "false_positive" if full else None
    if not covers_any(extraction, gold):
        if found_span:
            return "candidate_extraction_failure"
        return "retrieval_span_not_reached" if found_block else "retrieval_failure"
    if not covers_any(full, gold):
        eligible = [row for row in ranked if row["matched_terms"] and row["coverage"] >= MIN_COVERAGE]
        if not covers_any(eligible, gold):
            return "filtering_failure"
        if not covers_any(select_answers(ranked, max(1, len(ranked))), gold):
            return "redundancy_filtering_failure"
        return "ranking_failure"
    if not covers_any(full[:1], gold):
        return "ranking_failure_at_1"
    return "excessive_context" if measure_answer(full, gold)["span_f1"] < 0.5 else None


def summarize(rows: list[dict]) -> dict:
    positive = [row for row in rows if row["answerable"]]
    negative = [row for row in rows if not row["answerable"]]

    def average(values, key):
        return sum(row[key] for row in values) / len(values) if values else None

    metrics = {
        "answerable_count": len(positive), "unanswerable_count": len(negative),
        "candidate_recall": average(positive, "candidate_found"),
        "retrieval_block_coverage": average(positive, "retrieval_block_found"),
        "retrieval_span_overlap": average(positive, "retrieval_span_found"),
    }
    for mode in ("baseline", "reranked", "full"):
        pos = [row["metrics"][mode] for row in positive]
        neg = [row["metrics"][mode] for row in negative]
        metrics[mode] = {
            "hit_rate_at_1": average(pos, "hit_at_1"), "hit_rate_at_3": average(pos, "hit_at_3"),
            "mrr_at_3": average(pos, "rr_at_3"), "exact_span_match": average(pos, "exact_span_match"),
            "span_f1": average(pos, "span_f1"), "no_answer_accuracy": average(neg, "empty"),
            "empty_answerable_count": sum(row["empty"] for row in pos),
            "empty_unanswerable_count": sum(row["empty"] for row in neg),
            "false_positive_count": sum(not row["empty"] for row in neg),
        }
    return metrics


def evaluate_qa(
    chunks: str | Path, annotations: str | Path, *, structure: str | Path | None = None,
    output: str | Path | None = None,
) -> dict:
    source = load_answer_source(chunks, structure)
    annotations_path = resolve_reference(Path.cwd() / "_", str(annotations))
    dataset, questions = load_questions(source, annotations_path)
    index = build_search_index(source.corpus, "tfidf")
    rows = []
    for row in questions:
        question = prepare_question(row["question"])
        retrieval, extracted = question_candidates(source, index, question, top_k=5)
        candidates, gold = extracted["candidates"], row["gold_answers"]
        ranked = rank_candidates(candidates, question)
        # Для честного сравнения формулы обе первые выдачи не фильтруем.
        answers = {"baseline": candidates[:3], "reranked": ranked[:3], "full": select_answers(ranked)}
        found_block = any(hit["block_id"] == span["block_id"] for hit in retrieval["results"] for span in gold)
        found_span = any(
            overlap_length(hit, span) > 0 and has_content(
                source.blocks[span["block_id"]]["text"][
                    max(hit["start_char"], span["start_char"]):min(hit["end_char"], span["end_char"])
                ]
            )
            for hit in retrieval["results"] for span in gold
        )
        rows.append({
            **row, "retrieval_chunk_ids": [hit["chunk_id"] for hit in retrieval["results"]],
            "retrieval_block_found": found_block, "retrieval_span_found": found_span,
            "candidate_found": covers_any(candidates, gold), "candidates": candidates,
            "answers": answers, "metrics": {key: measure_answer(value, gold) for key, value in answers.items()},
            "failure": observed_failure(gold, candidates, ranked, answers["full"], found_block, found_span),
        })
    report = {
        "schema_version": 1, "dataset": dataset, "source_chunks": str(source.corpus.path),
        "source_structure": str(source.structure_path), "source_annotations": str(annotations_path),
        "block_count": len(source.blocks), "chunk_count": len(source.corpus.chunks), "question_count": len(rows),
        "settings": {
            "algorithm": "tfidf", "tokenizer": "basic", "top_k": 5, "top_answers": 3,
            "max_candidate_chars": MAX_CANDIDATE_CHARS, "max_candidates": MAX_CANDIDATES,
            "weights": dict(WEIGHTS), "min_coverage": MIN_COVERAGE, "overlap_limit": OVERLAP_LIMIT,
        },
        "splits": {},
    }
    for split in ("dev", "test"):
        selected = [row for row in rows if row["split"] == split]
        report["splits"][split] = {
            "metrics": summarize(selected), "questions": selected,
            "failed_question_ids": [row["question_id"] for row in selected if row["failure"]],
        }
    if output is not None:
        save_answer_json(report, output, source.protected_paths + (annotations_path,))
    return report
