from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .answer_candidates import read_answer_json
from .ranker_data import SPLITS, candidate_label, digest, json_bytes, verify_split
from .ranker_features import check_features, feature_schema
from .search_corpus import valid_id
from .tfidf_search import SearchError


@dataclass(frozen=True, slots=True)
class RankerData:
    directory: Path
    meta: dict
    audit: dict[str, dict]

    def checked_bytes(self, name: str) -> bytes:
        try:
            raw = (self.directory / name).read_bytes()
        except OSError as error:
            raise SearchError(f"Не удалось прочитать файл датасета: {name}.") from error
        if self.meta["file_hashes"].get(name) != digest(raw):
            raise SearchError(f"Файл датасета изменился: {name}.")
        return raw


def load_ranker_data(directory: str | Path) -> RankerData:
    path = Path(directory).expanduser()
    meta = read_answer_json(path / "dataset_meta.json")
    if any(meta.get(key) != value or type(meta.get(key)) is not type(value)
           for key, value in feature_schema().items()):
        raise SearchError("Схема признаков датасета не совпала.")
    if (not isinstance(meta.get("file_hashes"), dict) or not isinstance(meta.get("settings"), dict)
            or meta.get("dataset_id") != digest(json_bytes({k: v for k, v in meta.items() if k != "dataset_id"}))):
        raise SearchError("Метаданные датасета повреждены.")
    provisional = RankerData(path, meta, {})
    try:
        records = json.loads(provisional.checked_bytes("split_manifest.json"))["questions"]
        if not isinstance(records, list) or not records or any(
            not isinstance(row, dict) or not all(valid_id(row.get(key)) for key in ("question_id", "source_id", "group_id"))
            for row in records
        ):
            raise ValueError
        verify_split(records)
    except (ValueError, KeyError, TypeError) as error:
        raise SearchError(f"Неверное разбиение датасета: {error}") from error
    return RankerData(path, meta, {row["question_id"]: row for row in records})


def load_ranker_split(data: RankerData, split: str) -> tuple[list[dict], dict[str, list[dict]]]:
    if split not in SPLITS:
        raise SearchError("Неизвестная выборка ранжировщика.")
    try:
        questions = [json.loads(line) for line in data.checked_bytes(f"{split}_questions.jsonl").splitlines()]
        pairs = [json.loads(line) for line in data.checked_bytes(f"{split}.jsonl").splitlines()]
        if not questions:
            raise ValueError
        expected = {qid for qid, row in data.audit.items() if row["split"] == split}
        by_question = {row["question_id"]: row for row in questions}
        if set(by_question) != expected or len(by_question) != len(questions):
            raise ValueError
        grouped = {qid: [] for qid in by_question}
        seen = set()
        for pair in pairs:
            qid, candidate_id = pair["question_id"], pair["candidate_id"]
            question = by_question[qid]
            check_features(pair.get("features"))
            if (not valid_id(candidate_id) or (qid, candidate_id) in seen or type(pair.get("label")) is not int
                    or pair["label"] not in (0, 1)
                    or any(pair[key] != question[key] for key in ("source_id", "group_id", "split", "question"))
                    or pair["label"] != candidate_label(pair["source_id"], pair, question["gold_answers"])):
                raise ValueError
            seen.add((qid, candidate_id))
            grouped[qid].append(pair)
        for qid, row in by_question.items():
            groups, audit = grouped[qid], data.audit[qid]
            if (row["candidate_count"] != len(groups) or row["positive_count"] != sum(item["label"] for item in groups)
                    or type(row["answerable"]) is not bool or row["answerable"] != bool(row["gold_answers"])
                    or any(row[key] != audit[key] for key in ("source_id", "group_id", "split"))):
                raise ValueError
    except (ValueError, KeyError, TypeError, RecursionError) as error:
        raise SearchError(f"Повреждены пары или вопросы выборки {split}: {error}") from error
    return questions, grouped
