from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .answer_candidates import MAX_CANDIDATES, candidate_line_refs, extract_candidates, positive_int, save_answer_json
from .answer_ranking import MIN_COVERAGE, OVERLAP_LIMIT, WEIGHTS, Question, prepare_question, rank_candidates, select_answers
from .collection_search import CollectionIndex, PageKey, build_collection_index
from .ranker_data import ranker_settings
from .ranker_features import FEATURE_SCHEMA_VERSION, candidate_vectors
from .ranker_inference import CALIBRATION_FILE, LoadedRanker, load_neural_ranker, neural_order, read_calibration, select_neural_answers
from .search_corpus import valid_id
from .sentence_spans import has_content
from .tfidf_search import SearchError


NEURAL_NOTICE = ("Экспериментальный режим: модель и порог обучались на одностраничной выдаче. "
                 "Оценка не является вероятностью правильного ответа.")


def source_page_key(row: dict) -> PageKey:
    return row.get("document_id"), row.get("page_id")


def source_span_key(row: dict) -> tuple:
    return (*source_page_key(row), row.get("block_id"), row.get("start_char"), row.get("end_char"))


def collection_candidates(index: CollectionIndex, question: Question, top_k: int) -> tuple[dict, list[dict], int]:
    positive_int(top_k, "Число фрагментов")
    if index.model.tokenizer != question.tokenizer:
        raise SearchError("Режим обработки корпуса и вопроса должен совпадать.")
    retrieval = index.search_tokens(question.search_tokens if question.informative else (), question.text, top_k)
    candidates, dropped = extract_collection_candidates(index, retrieval)
    return retrieval, candidates, dropped


def extract_collection_candidates(index: CollectionIndex, retrieval: dict) -> tuple[list[dict], int]:
    page_hits = defaultdict(list)
    for rank, hit in enumerate(retrieval["results"], start=1):
        page_key = source_page_key(hit)
        key = (*page_key, hit["chunk_id"])
        trusted = index.chunks.get(key)
        if (trusted is None or hit["rank"] != rank or any(hit.get(name) != trusted.get(name) for name in
                ("chunk_key", "block_id", "text", "start_char", "end_char", "line_ids", "source_structure"))):
            raise SearchError("Поисковый фрагмент не совпал с исходной страницей.")
        # Локальный extractor проверяет оригинальные ID, но получает глобальные места.
        page_hits[page_key].append({name: hit[name] for name in
                                   ("chunk_id", "block_id", "text", "start_char", "end_char", "line_ids", "rank")
                                   if name in hit})
    candidates, total = [], 0
    for key, hits in page_hits.items():
        entry = index.pages[key]
        found = extract_candidates(entry.source, {"results": hits}, preserve_ranks=True)
        total += found["candidate_count_before_limit"]
        for row in found["candidates"]:
            candidate = {**row, **entry.fields()}
            candidate["candidate_key"] = list(source_span_key(candidate))
            candidate["source_chunk_keys"] = [[*key, chunk_id] for chunk_id in row["source_chunk_ids"]]
            candidates.append(candidate)
    # Места страниц уже глобальные; устойчивая сортировка сохраняет локальный порядок.
    candidates.sort(key=lambda row: row["retrieval_rank"])
    candidates = candidates[:MAX_CANDIDATES]
    for i, row in enumerate(candidates, 1):
        row["candidate_id"] = f"candidate_{i:04d}"
    return candidates, total - len(candidates)


def verified_citation(index: CollectionIndex, answer: dict) -> dict:
    key = source_page_key(answer)
    if not all(valid_id(value) for value in key) or key not in index.pages:
        raise SearchError("Цитата ссылается на страницу вне выбранной области.")
    entry = index.pages[key]
    if any(type(answer.get(name)) is not type(value) or answer.get(name) != value
           for name, value in entry.fields().items()):
        raise SearchError("Поля цитаты не совпали с документом и страницей.")
    block_id = answer.get("block_id")
    block = entry.source.blocks.get(block_id) if valid_id(block_id) else None
    start, end = answer.get("start_char"), answer.get("end_char")
    candidate_key = answer.get("candidate_key")
    if (block is None or type(start) is not int or type(end) is not int or not 0 <= start < end <= len(block["text"])
            or answer.get("text") != block["text"][start:end]
            or candidate_key != list(source_span_key(answer)) or any(type(value) is not int for value in candidate_key[3:])):
        raise SearchError("Текст цитаты не совпал с исходным диапазоном.")
    ids, bbox = candidate_line_refs(entry.source, block_id, start, end)
    reported_bbox = answer.get("line_region_bbox")
    if (answer.get("line_ids") != ids or reported_bbox != bbox
            or (bbox is not None and any(type(value) is not int for value in reported_bbox))):
        raise SearchError("Строки или координаты цитаты не совпали с исходными.")
    chunk_ids = answer.get("source_chunk_ids")
    if (not isinstance(chunk_ids, list) or not chunk_ids or not all(valid_id(value) for value in chunk_ids)
            or len(set(chunk_ids)) != len(chunk_ids)
            or answer.get("source_chunk_keys") != [[*key, value] for value in chunk_ids]):
        raise SearchError("В цитате неверные ссылки на фрагменты.")
    for chunk_id in chunk_ids:
        row = index.chunks.get((*key, chunk_id))
        if (row is None or row["block_id"] != block_id or max(start, row["start_char"]) >= min(end, row["end_char"])
                or not has_content(block["text"][max(start, row["start_char"]):min(end, row["end_char"])])):
            raise SearchError("Фрагмент цитаты не относится к извлечённому диапазону.")
    citation = {**entry.fields(), "block_id": block_id, "line_ids": ids, "start_char": start, "end_char": end,
                "source_chunk_ids": chunk_ids, "source_chunk_keys": answer["source_chunk_keys"]}
    if bbox is not None:
        citation["line_region_bbox"] = bbox
    if "source_image" in entry.source.metadata:
        citation["source_image"] = entry.source.metadata["source_image"]
    if "rank" in answer:
        citation["citation_id"] = answer["rank"]
    return citation


def with_citations(index: CollectionIndex, answers: list[dict]) -> list[dict]:
    return [{**row, "citation": verified_citation(index, row)} for row in answers]


def collection_ranked(candidates: list[dict], question: Question, neural: LoadedRanker | None = None) -> list[dict]:
    if neural is None:
        return rank_candidates(candidates, question)
    return neural_order(neural, candidate_vectors(candidates, question))


def answer_collection(
    collection: str | Path, question: str, *, document_ids: list[str] | None = None,
    page_keys: list[PageKey] | None = None, top_k: int = 5, top_answers: int = 3,
    algorithm: str = "tfidf", tokenizer: str = "basic", ranker: str = "heuristic",
    ranker_checkpoint: str | Path | None = None, ranker_device: str = "cpu", output: str | Path | None = None,
) -> dict:
    positive_int(top_k, "Число фрагментов")
    positive_int(top_answers, "Число ответов")
    if ranker not in ("heuristic", "neural") or (ranker_checkpoint is None) != (ranker == "heuristic"):
        raise SearchError("Выберите heuristic или neural; только для neural нужен --ranker-checkpoint.")
    prepared = prepare_question(question, tokenizer)
    index = build_collection_index(collection, document_ids=document_ids, page_keys=page_keys,
                                   algorithm=algorithm, tokenizer=tokenizer)
    retrieval, candidates, dropped = collection_candidates(index, prepared, top_k)
    ranker_meta, warnings = {"type": ranker}, list(index.warnings)
    protected = index.protected_paths
    model, threshold = None, None
    if ranker == "neural":
        model = load_neural_ranker(ranker_checkpoint, device=ranker_device,
                                   settings=ranker_settings(algorithm, tokenizer, top_k))
        threshold = read_calibration(model)["threshold"]
        ranker_meta.update(checkpoint=str(model.path), checkpoint_sha256=model.sha256, threshold=threshold,
                           feature_schema_version=FEATURE_SCHEMA_VERSION, experimental=True,
                           threshold_scope="single_page_dev", score_type="sigmoid")
        warnings.append(NEURAL_NOTICE)
        protected += (model.path, model.path.with_name(CALIBRATION_FILE))
    ranked = collection_ranked(candidates, prepared, model)
    selected = select_answers(ranked, top_answers) if threshold is None else select_neural_answers(ranked, threshold, top_answers)
    answers = with_citations(index, selected)
    report = {
        "schema_version": 1, "method": "extractive_heuristic", "question": question, "question_type": prepared.kind,
        "scope": {"type": "collection", **index.scope()}, "source_collection": str(index.collection.path),
        "informative_terms": list(dict.fromkeys(prepared.informative)),
        "retrieval": {key: retrieval[key] for key in ("algorithm", "tokenizer", "top_k", "result_count")},
        "ranking": {"weights": dict(WEIGHTS), "min_coverage": MIN_COVERAGE, "overlap_limit": OVERLAP_LIMIT},
        "ranker": ranker_meta, "candidate_count": len(candidates), "truncated_candidate_count": dropped,
        "answer_count": len(answers), "answers": answers, "top_answers": top_answers,
        "status": "candidates_found" if answers else "no_suitable_candidate", "warnings": warnings,
    }
    if not answers:
        report["reason"] = (
            "no_informative_terms" if not prepared.informative else
            "no_retrieval_results" if not retrieval["result_count"] else
            "no_candidates" if not candidates else
            "below_neural_threshold" if model is not None and select_answers(ranked, 1) else "not_enough_overlap"
        )
    if output is not None:
        save_answer_json(report, output, protected)
    return report
