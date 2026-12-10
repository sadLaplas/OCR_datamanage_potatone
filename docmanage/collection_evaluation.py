from __future__ import annotations

from pathlib import Path

from .answer_candidates import read_answer_json, save_answer_json
from .answer_ranking import MIN_COVERAGE, prepare_question, select_answers
from .collection_qa import (
    NEURAL_NOTICE, collection_candidates, collection_ranked, source_page_key, source_span_key, verified_citation, with_citations,
)
from .collection_search import CollectionIndex, build_collection_index
from .document_collection import input_path, text_field
from .qa_evaluation import covers_any, measure_answer
from .ranker_data import digest, json_bytes, ranker_settings
from .ranker_evaluation import aggregate_answers
from .ranker_inference import CALIBRATION_FILE, load_neural_ranker, read_calibration, select_neural_answers
from .ranker_records import load_ranker_data
from .search_corpus import tokenize, valid_id
from .search_evaluation import summarize_rankings
from .tfidf_search import SearchError


VARIANTS = (("tfidf", "basic"), ("tfidf", "stem"), ("bm25", "basic"), ("bm25", "stem"))
TOP_K, TOP_ANSWERS = 5, 3


def rate(numerator: int | float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def chunk_key(row: dict) -> tuple:
    return (*source_page_key(row), row.get("chunk_id"))


def metric_spans(rows: list[dict]) -> list[dict]:
    # Старые метрики принимают block_id; подаём полный составной ключ блока.
    return [{**row, "block_id": source_span_key(row)[:3]} for row in rows]


def qa_metrics(rows: list[tuple[dict, list[dict]]]) -> dict:
    cases, source_hits, n, evidence = [], 0, 0, []
    for annotation, answers in rows:
        gold = annotation["gold_answers"]
        cases.append(({"answerable": bool(gold), "gold_answers": metric_spans(gold)}, metric_spans(answers)))
        if gold:
            n += 1
            sources = {source_page_key(span) for span in gold}
            found = {source_page_key(row) for row in answers[:TOP_ANSWERS]}
            source_hits += bool(answers and source_page_key(answers[0]) in sources)
            if len(sources) > 1:
                evidence.append(len(sources & found) / len(sources))
    return {**aggregate_answers(cases), "source_hit_at_1": rate(source_hits, n),
            "evidence_source_recall_at_3": rate(sum(evidence), len(evidence)),
            "multi_source_question_count": len(evidence)}


def search_metrics(rows: list[tuple[dict, list[dict]]]) -> dict:
    positive = [(row, hits) for row, hits in rows if row["relevant_chunks"]]
    keys = [(row["relevant_chunks"], [chunk_key(hit) for hit in hits]) for row, hits in rows]
    # Сериализуем ключи списками JSON, чтобы разделители в ID не создавали совпадений.
    cases = [([json_bytes(key).decode() for key in gold], [json_bytes(key).decode() for key in found])
             for gold, found in keys]
    one, five = summarize_rankings(cases, 1), summarize_rankings(cases, TOP_K)
    docs = sum(bool({key[0] for key in row["relevant_chunks"]} & {hit["document_id"] for hit in hits[:TOP_K]})
               for row, hits in positive)
    pages = sum(bool({key[:2] for key in row["relevant_chunks"]} & {source_page_key(hit) for hit in hits[:TOP_K]})
                for row, hits in positive)
    return {"hit_at_1": one["hit_rate"], "hit_at_5": five["hit_rate"], "mrr_at_5": five["mrr"],
            "precision_at_5": five["precision"], "recall_at_5": five["recall"],
            "document_hit_at_5": rate(docs, len(positive)), "page_hit_at_5": rate(pages, len(positive)),
            "unanswerable_count": five["negative_count"], "empty_unanswerable_count": five["empty_count"]}


def scope_counts(cases: list[tuple[CollectionIndex, list[dict]]], citations: bool = False) -> dict:
    total = invalid = outside = affected = 0
    for index, answers in cases:
        violated = False
        for answer in answers:
            total += 1
            page = source_page_key(answer)
            if not all(valid_id(value) for value in page) or page not in index.pages:
                outside += 1
                violated = True
            if citations:
                try:
                    invalid += verified_citation(index, answer) != answer.get("citation")
                except SearchError:
                    invalid += 1
        affected += violated
    result = {"result_count": total, "outside_count": outside, "scope_violation_rate": rate(outside, total),
              "queries_with_scope_violation": affected}
    if citations:
        result.update(citation_count=total, bad_citations=invalid, citation_integrity=rate(total - invalid, total))
    return result


def checked_annotations(path: Path, whole: CollectionIndex, get_index) -> tuple[dict, list[dict]]:
    data = read_answer_json(path)
    if data.get("origin") not in ("authored", "synthetic", "real_ocr") or not isinstance(data.get("examples"), list):
        raise SearchError("В разметке нужно происхождение данных и список examples.")
    rows, qids, query_ids, signatures, split_facts = [], set(), set(), set(), {}
    for record in data["examples"]:
        if not isinstance(record, dict):
            raise SearchError("Неверная запись разметки.")
        qid, query_id = text_field(record, "question_id"), text_field(record, "query_id")
        question, query, category = (text_field(record, field) for field in ("question", "query", "category"))
        split, doc_ids, pages = record.get("split"), record.get("selected_document_ids", []), record.get("selected_pages", [])
        if (split not in ("dev", "test") or qid in qids or query_id in query_ids or not tokenize(query)
                or not tokenize(question) or not isinstance(doc_ids, list) or not all(valid_id(value) for value in doc_ids)
                or not isinstance(pages, list) or any(
                    not isinstance(key, list) or len(key) != 2 or not all(valid_id(value) for value in key) for key in pages
                )):
            raise SearchError(f"Неверный или повторный вопрос либо область: {qid}.")
        signature = (tokenize(question), tuple(sorted(doc_ids)), tuple(sorted(map(tuple, pages))))
        if signature in signatures:
            raise SearchError(f"Вопрос в одной области повторяется: {qid}.")
        qids.add(qid)
        query_ids.add(query_id)
        signatures.add(signature)
        for label in ("fact_id", "family_id"):
            if label in record:
                value = text_field(record, label)
                if split_facts.setdefault((label, value), split) != split:
                    raise SearchError(f"Один факт или шаблон попал в dev и test: {value}.")
        index = get_index("tfidf", "basic", doc_ids, pages)
        chunks, gold = record.get("relevant_chunks"), record.get("gold_answers")
        if (not isinstance(chunks, list) or not isinstance(gold, list) or any(
            not isinstance(key, list) or len(key) != 3 or not all(valid_id(value) for value in key)
            or tuple(key) not in index.chunks for key in chunks
        )):
            raise SearchError(f"Неверные релевантные фрагменты: {qid}.")
        relevant = list(map(tuple, chunks))
        if len(set(relevant)) != len(relevant):
            raise SearchError(f"Релевантные фрагменты повторяются: {qid}.")
        spans = set()
        for span in gold:
            if not isinstance(span, dict) or not all(valid_id(span.get(k)) for k in ("document_id", "page_id", "block_id")):
                raise SearchError(f"Неверный источник размеченного ответа: {qid}.")
            page = whole.pages.get(source_page_key(span))
            block = page.source.blocks.get(span["block_id"]) if page else None
            start, end = span.get("start_char"), span.get("end_char")
            if (block is None or type(start) is not int or type(end) is not int or not 0 <= start < end <= len(block["text"])
                    or span.get("text") != block["text"][start:end] or source_span_key(span) in spans):
                raise SearchError(f"Неверный исходный диапазон ответа: {qid}.")
            spans.add(source_span_key(span))
        scoped_gold = [span for span in gold if source_page_key(span) in index.pages]
        if record.get("answerable_in_collection") is not bool(gold) or record.get("answerable_in_scope") is not bool(scoped_gold):
            raise SearchError(f"Отвечаемость не совпала с указанной областью: {qid}.")
        rows.append({**record, "category": category, "selected_document_ids": doc_ids, "selected_pages": pages,
                     "collection_gold": gold, "gold_answers": scoped_gold, "relevant_chunks": relevant})
    if {row["split"] for row in rows} != {"dev", "test"}:
        raise SearchError("В разметке нужны dev и test.")
    return data, rows


def check_training_independence(index: CollectionIndex, rows: list[dict], training_data, dataset_id: str) -> dict:
    if training_data is None:
        return {"status": "training_manifest_not_supplied"}
    data = load_ranker_data(training_data)
    if data.meta["dataset_id"] != dataset_id:
        raise SearchError("Манифест обучения относится к другому checkpoint.")
    train = [row for row in data.audit.values() if row["split"] in ("train", "dev")]
    document_ids = set(index.documents)
    pages = [list(entry.source.blocks.values()) for entry in index.pages.values()]
    page_hashes = {digest(json_bytes(tokenize(" ".join(block["text"] for block in blocks)))) for blocks in pages}
    question_hashes = {digest(json_bytes(tokenize(row["question"]))) for row in rows}
    for key, values in (
        ("source_id", document_ids), ("document_id", document_ids), ("group_id", document_ids),
        ("page_hash", page_hashes), ("question_hash", question_hashes),
        ("fact_id", {row["fact_id"] for row in rows if "fact_id" in row}),
        ("family_id", {row["family_id"] for row in rows if "family_id" in row}),
    ):
        if any(row.get(key) in values for row in train):
            raise SearchError(f"Коллекция пересекается с данными обучения по полю {key}.")
    return {"status": "no_exact_overlap", "checked_training_questions": len(train),
            "limitation": "Смысловые повторы автоматически не проверяются."}


def evaluate_collection(
    collection: str | Path, annotations: str | Path, output: str | Path, *,
    checkpoint: str | Path | None = None, training_data: str | Path | None = None, device: str = "cpu",
) -> dict:
    whole = build_collection_index(collection)
    cache = {("tfidf", "basic", (), ()): whole}

    def get_index(algorithm, tokenizer, doc_ids, pages):
        key = (algorithm, tokenizer, tuple(sorted(doc_ids)), tuple(sorted(map(tuple, pages))))
        if key not in cache:
            cache[key] = build_collection_index(
                whole.collection, document_ids=list(key[2]), page_keys=list(key[3]), algorithm=algorithm, tokenizer=tokenizer,
            )
        return cache[key]

    annotation_path = input_path(annotations)
    data, rows = checked_annotations(annotation_path, whole, get_index)
    protected = (*whole.protected_paths, annotation_path)
    model, threshold, transfer = None, None, None
    if checkpoint is not None:
        model = load_neural_ranker(checkpoint, device=device, settings=ranker_settings("tfidf", "basic", TOP_K))
        threshold = read_calibration(model)["threshold"]
        transfer = {"checkpoint": str(model.path), "checkpoint_sha256": model.sha256, "threshold": threshold,
                    "threshold_scope": "single_page_dev", "experimental": True, "notice": NEURAL_NOTICE,
                    "independence": check_training_independence(whole, rows, training_data, model.dataset_id)}
        protected += (model.path, model.path.with_name(CALIBRATION_FILE))

    modes = ("retrieval", "heuristic", "neural") if model is not None else ("retrieval", "heuristic")
    report = {
        "schema_version": 1, "collection_id": whole.collection.collection_id, "origin": data["origin"],
        "annotations": str(annotation_path), "corpus": {**whole.scope(), "blocks": sum(
            len(page.source.blocks) for page in whole.pages.values()), "chunks": len(whole.chunks),
            "indexed_chunks": whole.model.indexed_chunk_count, "excluded_chunks": len(whole.chunks) - whole.model.indexed_chunk_count},
        "query_count": len(rows), "question_count": len(rows), "top_k": TOP_K, "top_answers": TOP_ANSWERS,
        "qa_retrieval": {"algorithm": "tfidf", "tokenizer": "basic"},
        "neural_transfer": transfer, "splits": {},
        "limitations": ["Цитаты подтверждают привязку к тексту, а не истинность сведений.",
                        "Учебная коллекция не заменяет оценку на новых реальных документах."],
    }
    for split in ("dev", "test"):
        split_rows = [row for row in rows if row["split"] == split]
        search_report = {}
        for algorithm, tokenizer in VARIANTS:
            cases, scoped = [], []
            for row in split_rows:
                index = get_index(algorithm, tokenizer, row["selected_document_ids"], row["selected_pages"])
                hits = index.search(row["query"], TOP_K)["results"]
                cases.append((row, hits))
                scoped.append((index, hits))
            search_report[f"{algorithm}_{tokenizer}"] = {
                **search_metrics(cases), **scope_counts(scoped),
                "queries": [{"query_id": row["query_id"], "results": hits} for row, hits in cases],
            }
        cases = {mode: {name: [] for name in modes} for mode in ("raw", "full")}
        scopes = {mode: {name: [] for name in modes} for mode in cases}
        details, available = [], 0
        for row in split_rows:
            index = get_index("tfidf", "basic", row["selected_document_ids"], row["selected_pages"])
            question = prepare_question(row["question"])
            retrieval, candidates, dropped = collection_candidates(index, question, TOP_K)
            gold = metric_spans(row["gold_answers"])
            available += covers_any(metric_spans(candidates), gold)
            heuristic = collection_ranked(candidates, question)
            features = {item["candidate_id"]: item for item in heuristic}
            ranked = {"retrieval": [features[item["candidate_id"]] for item in candidates], "heuristic": heuristic}
            if model is not None:
                ranked["neural"] = collection_ranked(candidates, question, model)
            outputs = {"raw": {}, "full": {}}
            reasons = {}
            for name in modes:
                full = (select_neural_answers(ranked[name], threshold, TOP_ANSWERS) if name == "neural"
                        else select_answers(ranked[name], TOP_ANSWERS))
                raw = [{**item, "rank": i} for i, item in enumerate(ranked[name][:TOP_ANSWERS], 1)]
                for mode, chosen in (("raw", raw), ("full", full)):
                    answers = with_citations(index, chosen)
                    outputs[mode][name] = answers
                    cases[mode][name].append((row, answers))
                    scopes[mode][name].append((index, answers))
                if not gold:
                    reasons[name] = "false_positive" if full else None
                elif not covers_any(metric_spans(candidates), gold):
                    page_hit = any(source_page_key(hit) == source_page_key(span)
                                   for hit in retrieval["results"] for span in row["gold_answers"])
                    reasons[name] = "no_candidate_on_matched_page" if page_hit else "retrieval"
                elif not covers_any(metric_spans(full), gold):
                    eligible = [item for item in ranked[name] if item.get("matched_terms") and item["coverage"] >= MIN_COVERAGE]
                    reasons[name] = ("lexical_filter" if not covers_any(metric_spans(eligible), gold) else
                                     "threshold" if name == "neural" and not covers_any(metric_spans(
                                         [item for item in eligible if item["neural_score"] >= threshold]), gold)
                                     else "ranking_or_redundancy")
                else:
                    metric = measure_answer(metric_spans(full), gold)
                    reasons[name] = "ranking_at_1" if not metric["hit_at_1"] else (
                        "excessive_context" if metric["span_f1"] < 0.5 else None
                    )
            details.append({**row, "relevant_chunks": [list(key) for key in row["relevant_chunks"]],
                            "retrieval": retrieval["results"], "candidates": candidates, "truncated_candidates": dropped,
                            "outputs": outputs, "failures": reasons})
        n = sum(bool(row["gold_answers"]) for row in split_rows)
        report["splits"][split] = {
            "question_count": len(split_rows), "answerable_in_scope": n, "unanswerable_in_scope": len(split_rows) - n,
            "candidate_recall": rate(available, n), "search": search_report,
            "qa": {mode: {k: {**qa_metrics(cases[mode][k]), **scope_counts(scopes[mode][k], citations=True)}
                          for k in modes} for mode in cases},
            "questions": details,
        }
    compare = [row for row in rows if row["split"] == "test" and row.get("compare_scopes") and row["gold_answers"]]
    report["scope_comparison"] = compare_search_scopes(compare, whole, get_index)
    save_answer_json(report, output, protected)
    return report


def compare_search_scopes(rows: list[dict], whole: CollectionIndex, get_index) -> dict:
    result = {}
    for mode in ("document", "several", "collection"):
        search, qa, sizes = [], [], []
        for row in rows:
            correct = row["gold_answers"][0]["document_id"]
            others = [doc_id for doc_id in whole.documents if doc_id != correct]
            selection = [correct] if mode == "document" else [correct, *others[:1]] if mode == "several" else []
            index = get_index("tfidf", "basic", selection, [])
            scoped_gold = [span for span in row["gold_answers"] if source_page_key(span) in index.pages]
            relevant = [key for key in row["relevant_chunks"] if key in index.chunks]
            if not scoped_gold or not relevant:
                raise SearchError("В сравнении областей нужный источник должен быть доступен во всех областях.")
            search.append(({**row, "relevant_chunks": relevant}, index.search(row["query"], TOP_K)["results"]))
            question = prepare_question(row["question"])
            _, candidates, _ = collection_candidates(index, question, TOP_K)
            answers = select_answers(collection_ranked(candidates, question), TOP_ANSWERS)
            qa.append(({**row, "gold_answers": scoped_gold}, with_citations(index, answers)))
            sizes.append({"question_id": row["question_id"], "documents": len(index.documents), "pages": len(index.pages),
                          "chunks": len(index.chunks)})
        result[mode] = {"question_count": len(rows), "sizes": sizes, "search": search_metrics(search), "qa": qa_metrics(qa)}
    return result
