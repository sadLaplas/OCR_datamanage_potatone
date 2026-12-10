from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .answer_candidates import MAX_CANDIDATES, MAX_CANDIDATE_CHARS, load_answer_source, positive_int, read_answer_json
from .answer_ranking import prepare_question
from .bm25_search import DEFAULT_B, DEFAULT_K1
from .page_structure import save_page_json
from .qa_evaluation import covers, span_f1
from .question_answering import question_candidates
from .ranker_features import candidate_vectors, feature_schema
from .search import build_search_index, resolve_reference
from .search_corpus import tokenize, valid_id
from .text_chunking import chunk_page_structure
from .tfidf_search import SearchError


SPLITS = ("train", "dev", "test")


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode("utf-8")


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def split_groups(groups: list[str], seed: int) -> dict[str, str]:
    if type(seed) is not int or not 0 <= seed < 2 ** 32:
        raise SearchError("Seed должен быть целым числом от 0 до 2³²−1.")
    ordered = sorted(set(groups))
    if len(ordered) < 3:
        raise SearchError("Нужно хотя бы три независимые группы для train, dev и test.")
    random.Random(seed).shuffle(ordered)
    dev = min((len(ordered) - 1) // 2, max(1, round(0.15 * len(ordered))))
    train = len(ordered) - 2 * dev
    return {group: ("train" if i < train else "dev" if i < train + dev else "test")
            for i, group in enumerate(ordered)}


def verify_split(rows: list[dict]) -> None:
    seen = {key: {} for key in ("group_id", "source_id", "document_id", "page_hash",
                               "fact_id", "family_id", "question_hash")}
    question_ids = set()
    for row in rows:
        qid, split = row["question_id"], row["split"]
        if qid in question_ids or split not in SPLITS:
            raise SearchError(f"Вопрос повторяется или имеет неверную выборку: {qid}.")
        question_ids.add(qid)
        for key, positions in seen.items():
            value = row.get(key)
            if value is not None and positions.setdefault(value, split) != split:
                raise SearchError(f"Пересечение выборок по полю {key}: {value}.")


def authored_source(entry: dict, directory: Path) -> Path:
    texts = entry["blocks"]
    if not isinstance(texts, list) or not texts or any(not valid_id(text) or "\n" in text for text in texts):
        raise SearchError("Учебный источник должен содержать непустые однострочные блоки.")
    blocks = []
    for i, text in enumerate(texts, 1):
        line_id, bbox = f"line_{i:03d}", [0, i * 20, 800, i * 20 + 12]
        blocks.append({
            "block_id": f"block_{i:03d}", "text": text, "bbox": bbox, "line_ids": [line_id],
            "lines": [{"line_id": line_id, "text": text, "bbox": bbox}],
        })
    structure = {"page_id": entry["source_id"], "blocks": blocks, "block_count": len(blocks),
                 "line_count": len(blocks), "plain_text": "\n".join(texts)}
    chunks = chunk_page_structure(structure, 100)
    save_page_json(structure, directory / "page_structure.json")
    path = directory / "page_chunks.json"
    save_page_json({"source_structure": "page_structure.json", "chunks": chunks, "max_chars": 100}, path)
    return path


def checked_question(row: object, source_id: str, blocks: dict) -> dict:
    if not isinstance(row, dict) or not all(valid_id(row.get(key)) for key in ("question_id", "question", "category")):
        raise SearchError(f"В источнике {source_id} есть неверный вопрос.")
    qid, spans = row["question_id"], row.get("gold_answers")
    if type(row.get("answerable")) is not bool or not isinstance(spans, list) or bool(spans) != row["answerable"]:
        raise SearchError(f"Неверная разметка вопроса: {qid}.")
    gold, seen = [], set()
    for span in spans:
        if (not isinstance(span, dict) or span.get("source_id", source_id) != source_id
                or not valid_id(span.get("block_id")) or span["block_id"] not in blocks):
            raise SearchError(f"Неизвестный источник ответа: {qid}.")
        start, end = span.get("start_char"), span.get("end_char")
        text = blocks[span["block_id"]]["text"]
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text)
                or text[start:end] != span.get("text") or not text[start:end].strip()):
            raise SearchError(f"Границы ответа не совпали с источником: {qid}.")
        key = (span["block_id"], start, end)
        if key in seen:
            raise SearchError(f"Размеченный диапазон повторяется: {qid}.")
        seen.add(key)
        gold.append({"source_id": source_id, "block_id": span["block_id"],
                     "start_char": start, "end_char": end, "text": text[start:end]})
    result = {key: row[key] for key in ("question_id", "question", "category", "answerable")}
    for key in ("fact_id", "family_id"):
        if key in row:
            if not valid_id(row[key]):
                raise SearchError(f"Неверное поле {key}: {qid}.")
            result[key] = row[key]
    return {**result, "gold_answers": gold}


def candidate_label(source_id: str, candidate: dict, gold: list[dict]) -> int:
    return int(any(span["source_id"] == source_id and covers(candidate, span) for span in gold))


def dataset_stats(questions: list[dict], pairs: list[dict]) -> dict:
    positives = sum(row["label"] for row in pairs)
    answerable = sum(row["answerable"] for row in questions)
    missed = sum(row["answerable"] and not row["positive_count"] for row in questions)
    return {
        "sources": len({row["source_id"] for row in questions}), "groups": len({row["group_id"] for row in questions}),
        "questions": len(questions), "answerable": answerable, "unanswerable": len(questions) - answerable,
        "pairs": len(pairs), "positive": positives, "negative": len(pairs) - positives,
        "hard_negatives": sum(row["hard_negative"] for row in pairs),
        "questions_without_candidates": sum(not row["candidate_count"] for row in questions),
        "answerable_without_positive": missed, "candidate_recall": (answerable - missed) / answerable if answerable else None,
        "mean_candidates": len(pairs) / len(questions), "positive_rate": positives / len(pairs) if pairs else None,
        "question_types": dict(Counter(row["question_type"] for row in questions)),
    }


def ranker_settings(algorithm: str, tokenizer: str, top_k: int) -> dict:
    return {"algorithm": algorithm, "tokenizer": tokenizer, "top_k": top_k,
            "max_candidate_chars": MAX_CANDIDATE_CHARS, "max_candidates": MAX_CANDIDATES,
            "bm25_parameters": {"k1": DEFAULT_K1, "b": DEFAULT_B} if algorithm == "bm25" else None}


def prepare_ranker_dataset(
    manifest: str | Path, output: str | Path, *, seed: int = 42,
    algorithm: str = "tfidf", tokenizer: str = "basic", top_k: int = 5,
) -> dict:
    positive_int(top_k, "Число фрагментов")
    path = resolve_reference(Path.cwd() / "_", str(manifest))
    data = read_answer_json(path)
    entries = data.get("sources")
    if not valid_id(data.get("dataset")) or not isinstance(entries, list) or not entries:
        raise SearchError("В корпусе нужны название и список источников.")
    ids = set()
    for entry in entries:
        if (not isinstance(entry, dict) or not all(valid_id(entry.get(key)) for key in ("source_id", "group_id"))
                or entry.get("origin") not in ("authored", "synthetic", "real_ocr")
                or not isinstance(entry.get("questions"), list) or not entry["questions"]):
            raise SearchError("Неверная запись источника.")
        if entry["source_id"] in ids:
            raise SearchError("Идентификаторы источников повторяются.")
        ids.add(entry["source_id"])
    split_by_group = split_groups([entry["group_id"] for entry in entries], seed)
    provenance, all_questions, all_pairs, audit = {}, [], [], []

    with TemporaryDirectory(prefix="ranker-corpus-") as directory:
        prepared = []
        for i, entry in enumerate(entries):
            source_id, group_id = entry["source_id"], entry["group_id"]
            if "blocks" in entry and "chunks" not in entry and "structure" not in entry and entry["origin"] != "real_ocr":
                chunks = authored_source(entry, Path(directory) / str(i))
                structure = None
            elif "blocks" not in entry and valid_id(entry.get("chunks")):
                chunks = resolve_reference(path, entry["chunks"])
                structure = resolve_reference(path, entry["structure"]) if valid_id(entry.get("structure")) else None
            else:
                raise SearchError(f"Неверные файлы источника: {source_id}.")
            source = load_answer_source(chunks, structure, tokenizer)
            # Сверяем дубликаты с учётом регистра, переносов и пунктуации.
            page_hash = digest(json_bytes(tokenize(" ".join(b["text"] for b in source.blocks.values()))))
            provenance[source_id] = {"origin": entry["origin"], "page_hash": page_hash,
                                     "chunks_hash": digest(chunks.read_bytes()),
                                     "structure_hash": digest(source.structure_path.read_bytes())}
            questions = []
            split = split_by_group[group_id]
            for raw in entry["questions"]:
                row = checked_question(raw, source_id, source.blocks)
                question = prepare_question(row["question"], tokenizer)
                row.update(source_id=source_id, group_id=group_id, split=split, question_type=question.kind)
                questions.append((row, question))
                audit.append({**{key: row[key] for key in ("question_id", "source_id", "group_id", "split", "fact_id", "family_id")
                                 if key in row},
                              "document_id": source.metadata.get("document_id"), "page_hash": page_hash,
                              "question_hash": digest(json_bytes(tokenize(row["question"])))})
            prepared.append((source, questions))
        verify_split(audit)
        for source, questions in prepared:
            index = build_search_index(source.corpus, algorithm)
            for row, question in questions:
                retrieval, extracted = question_candidates(source, index, question, top_k)
                candidates = candidate_vectors(extracted["candidates"], question)
                gold = row["gold_answers"]
                negative = []
                pairs = []
                for item in candidates:
                    label = candidate_label(row["source_id"], item, gold)
                    record = {**item, **{key: row[key] for key in ("question_id", "question", "source_id", "group_id", "split")},
                              "label": label, "hard_negative": False,
                              "span_f1": max((span_f1(item, span) for span in gold), default=0.0)}
                    pairs.append(record)
                    if not label and item["coverage"] > 0:
                        negative.append(record)
                if negative:
                    max(negative, key=lambda item: item["final_score"])["hard_negative"] = True
                block_found = any(hit["block_id"] == span["block_id"] for hit in retrieval["results"] for span in gold)
                positive_count = sum(item["label"] for item in pairs)
                miss = None if not row["answerable"] or positive_count else (
                    "candidate_extraction" if block_found else "retrieval"
                )
                all_questions.append({**row, "candidate_count": len(pairs), "positive_count": positive_count,
                                      "retrieval_count": len(retrieval["results"]), "retrieval_gold_block": block_found,
                                      "missing_positive": miss})
                all_pairs.extend(pairs)

    settings = ranker_settings(algorithm, tokenizer, top_k)
    files, stats = {}, {}
    for split in SPLITS:
        questions = [row for row in all_questions if row["split"] == split]
        pairs = [row for row in all_pairs if row["split"] == split]
        stats[split] = dataset_stats(questions, pairs)
        files[f"{split}.jsonl"] = b"".join(map(json_bytes, pairs))
        files[f"{split}_questions.jsonl"] = b"".join(map(json_bytes, questions))
    if not stats["train"]["positive"] or not stats["train"]["negative"] or not stats["dev"]["answerable"]:
        raise SearchError("Для обучения нужны обе метки train и отвечаемые вопросы dev.")
    files["split_manifest.json"] = json_bytes({"group_splits": split_by_group, "questions": audit})
    meta = {"dataset": data["dataset"], "seed": seed, **feature_schema(), "settings": settings,
            "sources": provenance, "input_hash": digest(path.read_bytes()),
            "file_hashes": {name: digest(raw) for name, raw in files.items()},
            "stats": stats, "total": dataset_stats(all_questions, all_pairs)}
    meta["dataset_id"] = digest(json_bytes(meta))
    directory = Path(output).expanduser()
    try:
        # Новый каталог исключает смешивание результатов разных запусков.
        directory.mkdir(parents=True, exist_ok=False)
        for name, raw in {**files, "dataset_meta.json": json_bytes(meta)}.items():
            with (directory / name).open("xb") as file:
                file.write(raw)
    except (OSError, ValueError) as error:
        raise SearchError(f"Не удалось сохранить новый датасет: {directory}") from error
    return meta
