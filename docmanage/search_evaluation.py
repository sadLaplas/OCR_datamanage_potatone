from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from .bm25_search import Bm25Index
from .page_structure import PageStructureError, read_page_json, save_page_json
from .search import build_search_index, check_sources
from .search_corpus import load_search_corpus, tokenize, valid_id
from .tfidf_search import SearchError, TfidfIndex, validate_top_k


K_VALUES = (1, 3, 5)
SPLITS = ("dev", "test")


def unique_ids(values: object) -> bool:
    return (
        isinstance(values, (list, tuple))
        and all(valid_id(value) for value in values)
        and len(set(values)) == len(values)
    )


def load_annotations(path: Path, chunk_ids: set[str]) -> tuple[str, list[dict]]:
    try:
        payload = read_page_json(path)
    except (PageStructureError, RecursionError) as error:
        raise SearchError(f"Не удалось прочитать разметку: {path}") from error
    dataset, queries = payload.get("dataset"), payload.get("queries")
    if not valid_id(dataset) or not isinstance(queries, list) or not queries:
        raise SearchError("В разметке нужны название набора и непустой список запросов.")
    seen = set()
    positives = set()
    records = []
    for row in queries:
        if not isinstance(row, dict) or not valid_id(row.get("query_id")):
            raise SearchError("В разметке нужен query_id у каждого запроса.")
        query_id = row["query_id"]
        if query_id in seen:
            raise SearchError(f"Повторяется запрос: {query_id}")
        seen.add(query_id)
        query, split, category = row.get("query"), row.get("split"), row.get("category")
        ids = row.get("relevant_chunk_ids")
        if not valid_id(query) or not tokenize(query) or not valid_id(category) or split not in SPLITS:
            raise SearchError(f"Неверный текст, категория или часть набора у запроса {query_id}.")
        if not unique_ids(ids) or not set(ids) <= chunk_ids or (category == "no_match") != (not ids):
            raise SearchError(f"Неверные ссылки на фрагменты у запроса {query_id}.")
        if ids:
            positives.add(split)
        records.append({
            "query_id": query_id, "query": query, "split": split,
            "category": category, "relevant_chunk_ids": ids,
        })
    if positives != set(SPLITS):
        raise SearchError("В dev и test нужен хотя бы один запрос с релевантным фрагментом.")
    return dataset, records


def first_relevant(relevant: set[str], ranked: list[str], k: int) -> int | None:
    return next((i for i, item in enumerate(ranked[:k], start=1) if item in relevant), None)


def summarize_rankings(cases: list[tuple[list[str], list[str]]], k: int) -> dict:
    validate_top_k(k)
    hits, reciprocal, precision, recall, negatives, empty = 0, 0.0, 0.0, 0.0, 0, 0
    for relevant_ids, ranked in cases:
        if not unique_ids(relevant_ids) or not unique_ids(ranked):
            raise SearchError("Нужны списки уникальных идентификаторов фрагментов.")
        if not relevant_ids:
            negatives += 1
            empty += int(not ranked)
            continue
        relevant = set(relevant_ids)
        rank = first_relevant(relevant, ranked, k)
        hits += int(rank is not None)
        reciprocal += 1 / rank if rank else 0
        found = len(relevant.intersection(ranked[:k]))
        # Не занятые выдачей позиции всё равно входят в знаменатель Precision.
        precision += found / k
        recall += found / len(relevant)
    positives = len(cases) - negatives
    return {
        "positive_count": positives,
        "hit_rate": hits / positives if positives else None,
        "mrr": reciprocal / positives if positives else None,
        "precision": precision / positives if positives else None,
        "recall": recall / positives if positives else None,
        "negative_count": negatives,
        "empty_count": empty,
        "false_match_count": negatives - empty,
        "empty_result_rate": empty / negatives if negatives else None,
    }


def score_split(index: TfidfIndex | Bm25Index, queries: list[dict]) -> dict:
    cases = []
    categories = defaultdict(list)
    query_results = []
    for row in queries:
        ranked = [item["chunk_id"] for item in index.search(row["query"], top_k=max(K_VALUES))]
        relevant = row["relevant_chunk_ids"]
        case = (relevant, ranked)
        cases.append(case)
        categories[row["category"]].append(case)
        position = first_relevant(set(relevant), ranked, max(K_VALUES))
        query_results.append({
            **row, "ranked_chunk_ids": ranked, "first_relevant_rank": position,
        })
    return {
        "metrics": {str(k): summarize_rankings(cases, k) for k in K_VALUES},
        "by_category_at_5": {key: summarize_rankings(rows, 5) for key, rows in sorted(categories.items())},
        "query_results": query_results,
        "missed_query_ids_at_5": [
            row["query_id"] for row in query_results if row["relevant_chunk_ids"] and row["first_relevant_rank"] is None
        ],
        "false_match_query_ids": [
            row["query_id"] for row in query_results if not row["relevant_chunk_ids"] and row["ranked_chunk_ids"]
        ],
    }


def evaluate_search(chunks: str | Path, annotations: str | Path, output: str | Path | None = None) -> dict:
    try:
        annotations_path = Path(annotations).expanduser().resolve()
    except (OSError, ValueError, RuntimeError) as error:
        raise SearchError("Неверный путь к разметке.") from error
    basic = load_search_corpus(chunks)
    source_path = check_sources(basic)
    dataset, queries = load_annotations(annotations_path, {row["chunk_id"] for row in basic.chunks})
    split_rows = {split: [row for row in queries if row["split"] == split] for split in SPLITS}
    stemmed = tuple({**row, "tokens": tokenize(row["text"], "stem")} for row in basic.chunks)
    excluded = tuple(row["chunk_id"] for row in stemmed if not row["tokens"])
    if excluded != basic.excluded_chunk_ids:
        raise SearchError("Режимы обработки исключили разные фрагменты.")
    stem = replace(basic, chunks=stemmed, excluded_chunk_ids=excluded, tokenizer="stem")
    configurations = []
    for algorithm in ("tfidf", "bm25"):
        for corpus in (basic, stem):
            index = build_search_index(corpus, algorithm)
            configuration = {
                "algorithm": algorithm,
                "tokenizer": corpus.tokenizer,
                "indexed_chunk_count": index.indexed_chunk_count,
                "splits": {key: score_split(index, rows) for key, rows in split_rows.items()},
            }
            if isinstance(index, Bm25Index):
                configuration["parameters"] = {"k1": index.k1, "b": index.b}
            configurations.append(configuration)

    report = {
        "schema_version": 1,
        "dataset": dataset,
        "source_chunks": str(basic.path),
        "source_annotations": str(annotations_path),
        "corpus_chunk_count": len(basic.chunks),
        "query_count": len(queries),
        "positive_count": sum(bool(row["relevant_chunk_ids"]) for row in queries),
        "negative_count": sum(not row["relevant_chunk_ids"] for row in queries),
        "k_values": list(K_VALUES),
        "query_ids_by_split": {key: [row["query_id"] for row in rows] for key, rows in split_rows.items()},
        "configurations": configurations,
        "limitations": [
            "Один корпус и фиксированное разделение запросов; параметры не подбирались.",
            "Результаты не показывают качество поиска на новых документах.",
        ],
    }
    if output is not None:
        try:
            path = Path(output).expanduser()
            if source_path is not None and path.resolve() == source_path:
                raise SearchError("Нельзя сохранить отчёт на месте структуры страницы.")
            save_page_json(report, path)
        except (PageStructureError, OSError, ValueError, RuntimeError) as error:
            raise SearchError(f"Не удалось сохранить отчёт: {error}") from error
    return report
