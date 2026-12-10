from __future__ import annotations

from pathlib import Path

from .answer_candidates import AnswerSource, extract_candidates, load_answer_source, positive_int, save_answer_json
from .answer_ranking import MIN_COVERAGE, OVERLAP_LIMIT, WEIGHTS, Question, prepare_question, rank_candidates, select_answers
from .bm25_search import Bm25Index
from .search import build_search_index
from .tfidf_search import SearchError, TfidfIndex


def question_candidates(
    source: AnswerSource, index: TfidfIndex | Bm25Index, question: Question, top_k: int,
) -> tuple[dict, dict]:
    positive_int(top_k, "Число найденных фрагментов")
    if source.corpus.tokenizer != index.tokenizer or index.tokenizer != question.tokenizer:
        raise SearchError("Режим обработки корпуса и вопроса должен совпадать.")
    rows = index.search_tokens(question.search_tokens, top_k) if question.informative else []
    retrieval = {
        "query": question.text, "tokenizer": index.tokenizer, "top_k": top_k,
        "algorithm": "bm25" if isinstance(index, Bm25Index) else "tfidf_cosine",
        "result_count": len(rows), "results": rows,
    }
    if isinstance(index, Bm25Index):
        retrieval["parameters"] = {"k1": index.k1, "b": index.b}
    return retrieval, extract_candidates(source, retrieval)


def answer_question(
    chunks: str | Path, question: str, *, structure: str | Path | None = None,
    top_k: int = 5, top_answers: int = 3, algorithm: str = "tfidf", tokenizer: str = "basic",
    output: str | Path | None = None, ranker: str = "heuristic",
    ranker_checkpoint: str | Path | None = None, ranker_device: str = "cpu",
) -> dict:
    positive_int(top_k, "Число найденных фрагментов")
    positive_int(top_answers, "Число ответов")
    if ranker not in ("heuristic", "neural"):
        raise SearchError("Ранжировщик: heuristic или neural.")
    if ranker == "neural" and ranker_checkpoint is None:
        raise SearchError("Для neural укажите --ranker-checkpoint.")
    if ranker == "heuristic" and ranker_checkpoint is not None:
        raise SearchError("Checkpoint нужен только для нейросетевого ранжировщика.")
    prepared = prepare_question(question, tokenizer)
    source = load_answer_source(chunks, structure, tokenizer)
    index = build_search_index(source.corpus, algorithm)
    retrieval, extracted = question_candidates(source, index, prepared, top_k)
    ranker_meta = {"type": ranker}
    protected = source.protected_paths
    if ranker == "neural":
        from .ranker_data import ranker_settings
        from .ranker_features import FEATURE_SCHEMA_VERSION, candidate_vectors
        from .ranker_inference import (
            CALIBRATION_FILE, load_neural_ranker, neural_order, read_calibration, select_neural_answers,
        )

        model = load_neural_ranker(ranker_checkpoint, device=ranker_device,
                                   settings=ranker_settings(algorithm, tokenizer, top_k))
        threshold = read_calibration(model)["threshold"]
        ranked = neural_order(model, candidate_vectors(extracted["candidates"], prepared))
        answers = select_neural_answers(ranked, threshold, top_answers)
        ranker_meta.update(checkpoint=str(model.path), checkpoint_sha256=model.sha256, threshold=threshold,
                           feature_schema_version=FEATURE_SCHEMA_VERSION, score_type="sigmoid", threshold_split="dev")
        protected += (model.path, model.path.with_name(CALIBRATION_FILE))
    else:
        ranked = rank_candidates(extracted["candidates"], prepared)
        answers = select_answers(ranked, top_answers)
    report = {
        "schema_version": 1, "method": "extractive_heuristic", "question": question,
        "question_type": prepared.kind, "informative_terms": list(dict.fromkeys(prepared.informative)),
        **source.metadata, "source_chunks": str(source.corpus.path), "source_structure": str(source.structure_path),
        "retrieval": {key: value for key, value in retrieval.items() if key not in ("query", "results")},
        "ranking": {"weights": dict(WEIGHTS), "min_coverage": MIN_COVERAGE, "overlap_limit": OVERLAP_LIMIT},
        "ranker": ranker_meta,
        "candidate_count": extracted["candidate_count"],
        "truncated_candidate_count": extracted["truncated_candidate_count"],
        "top_answers": top_answers, "answer_count": len(answers), "answers": answers,
        "status": "candidates_found" if answers else "no_suitable_candidate",
    }
    if not answers:
        report["reason"] = (
            "no_informative_terms" if not prepared.informative else
            "no_retrieval_results" if not retrieval["result_count"] else
            "no_candidates" if not extracted["candidate_count"] else
            "below_neural_threshold" if ranker == "neural" and select_answers(ranked, 1) else "not_enough_overlap"
        )
    if output is not None:
        save_answer_json(report, output, protected)
    return report
