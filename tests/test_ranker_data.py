import json
from pathlib import Path

import pytest

from docmanage.answer_ranking import prepare_question
from docmanage.cli import main
from docmanage.ranker_data import candidate_label, prepare_ranker_dataset, split_groups, verify_split
from docmanage.ranker_features import FEATURE_NAMES, candidate_vectors, check_features, longest_run
from docmanage.tfidf_search import SearchError


MANIFEST = Path(__file__).with_name("ranker_fixtures") / "corpus.json"


def test_twelve_features_match_manual_examples():
    text = "Модель OCR 3.11 — это пример."
    raw = {"candidate_id": "c1", "candidate_type": "single_sentence", "block_id": "b",
           "text": text, "start_char": 0, "end_char": len(text), "retrieval_rank": 2}
    out, = candidate_vectors([raw], prepare_question("Что такое Модель OCR 3.11?"))
    assert dict(zip(FEATURE_NAMES, out["features"])) == pytest.approx({
        "query_coverage": 1, "token_cosine": 4 / (4 * 6) ** 0.5,
        "retrieval_prior": 0.5, "question_type_match": 1, "candidate_term_precision": 4 / 6,
        "exact_phrase_match": 1, "longest_query_run": 1, "candidate_length_ratio": len(text) / 600,
        "query_length_ratio": 4 / 32, "numeric_match": 1, "definition_marker": 1, "sentence_count_ratio": 0.5,
    })
    assert "features" not in raw
    with pytest.raises(SearchError):
        candidate_vectors([raw], prepare_question("Что такое Модель OCR?"), max_chars=1)
    assert candidate_vectors([], prepare_question("Что и как?")) == []


def test_runs_do_not_skip_or_reorder_terms():
    assert longest_run(("a", "b", "c"), ("b", "a", "x", "b", "c")) == 2
    assert longest_run(("a", "b"), ("b", "a")) == 1
    assert longest_run((), ("a",)) == 0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, -0.5, 1.1])
def test_invalid_features_are_rejected(value):
    with pytest.raises(SearchError):
        check_features([0.0] * 11 + [value])


def test_label_needs_complete_span_in_same_source():
    span = {"source_id": "s1", "block_id": "b", "start_char": 20, "end_char": 50}
    candidate = {"block_id": "b", "start_char": 10, "end_char": 70}
    assert candidate_label("s1", candidate, [span]) == 1
    assert candidate_label("s2", candidate, [span]) == 0
    assert candidate_label("s1", {**candidate, "start_char": 25}, [span]) == 0
    assert candidate_label("s1", candidate, []) == 0


@pytest.mark.parametrize("field", ["question_id", "group_id", "source_id", "document_id", "page_hash",
                                  "fact_id", "family_id", "question_hash"])
def test_split_detects_each_kind_of_leakage(field):
    a = {"question_id": "q1", "split": "train", field: "same"}
    b = {"question_id": "q2", "split": "test", field: "same"}
    with pytest.raises(SearchError):
        verify_split([a, b])
    assert set(split_groups(["a", "b", "c", "a"], 42).values()) == {"train", "dev", "test"}


def test_dataset_cli_contains_all_questions_and_reproducible_pairs(tmp_path, capsys):
    original = MANIFEST.read_bytes()
    a, b = tmp_path / "a", tmp_path / "b"
    assert main(["prepare-ranker-dataset", "--manifest", str(MANIFEST), "--output", str(a)]) == 0
    assert "сложных отрицательных" in capsys.readouterr().out
    meta = prepare_ranker_dataset(MANIFEST, b)
    assert meta == json.loads((a / "dataset_meta.json").read_bytes())
    assert all(file.read_bytes() == (b / file.name).read_bytes() for file in a.iterdir())
    assert meta["feature_names"] == list(FEATURE_NAMES)
    assert len(meta["sources"]) == 18 and meta["total"]["questions"] == 72
    assert meta["stats"]["test"]["questions"] == meta["stats"]["dev"]["questions"] == 12
    for split in ("train", "dev", "test"):
        questions = {row["question_id"]: row for line in (a / f"{split}_questions.jsonl").read_text().splitlines()
                     if (row := json.loads(line))}
        pairs = [json.loads(line) for line in (a / f"{split}.jsonl").read_text().splitlines()]
        assert sum(row["candidate_count"] for row in questions.values()) == len(pairs)
        assert any(row["hard_negative"] for row in pairs)
        for row in pairs:
            question = questions[row["question_id"]]
            assert row["label"] == candidate_label(row["source_id"], row, question["gold_answers"])
            assert len(row["text"]) == row["end_char"] - row["start_char"]
            check_features(row["features"])
    assert MANIFEST.read_bytes() == original
    with pytest.raises(SearchError):
        prepare_ranker_dataset(MANIFEST, a)
