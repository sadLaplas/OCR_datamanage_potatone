import json
import math
from pathlib import Path

import pytest

from docmanage.answer_ranking import final_score, matches_type, prepare_question, rank_candidates, select_answers
from docmanage.cli import main
from docmanage.question_answering import answer_question
from docmanage.tfidf_search import SearchError
from tests.test_answer_candidates import make_page


FIXTURES = Path(__file__).with_name("qa_fixtures")


@pytest.mark.parametrize(("text", "kind"), [
    ("Что такое OCR?", "definition"), ("What is OCR?", "definition"), ("Сколько слоёв?", "quantity"),
    ("How many lines?", "quantity"), ("Когда вышел Python?", "date"), ("В каком году?", "date"),
    ("Почему используется CTC?", "reason"), ("Why use CTC?", "reason"),
    ("Как работает OCR?", "process"), ("How does OCR work?", "process"),
    ("В чём разница BM25 и TF-IDF?", "comparison"), ("Сравни A и B", "comparison"),
    ("Какие строки сохранены?", "general"),
])
def test_question_type_is_a_hint(text, kind):
    assert prepare_question(text).kind == kind


def test_stop_words_are_removed_before_stemming_but_negation_survives():
    question = prepare_question("Что такое Модели для OCR, не в Python 3.11?", "stem")
    assert question.informative == ("модел", "ocr", "не", "python", "3", "11")
    assert question.search_tokens[:2] == ("что", "тако")
    assert prepare_question("Что и как?").informative == ()


@pytest.mark.parametrize("text", ["", " ", "???", None])
def test_bad_questions(text):
    with pytest.raises(SearchError):
        prepare_question(text)


@pytest.mark.parametrize(("values", "expected"), [
    ((1, 0.6, 1, 1), 0.90), ((0.5, 0.4, 0.5, 1), 0.50), ((0, 0, 0, 0), 0), ((1, 1, 1, 1), 1),
])
def test_formula_matches_independent_calculation(values, expected):
    assert final_score(dict(zip(("coverage", "cosine", "retrieval_prior", "type_match"), values))) == pytest.approx(expected)


@pytest.mark.parametrize("value", [-0.1, 1.1, math.nan, math.inf, True, None, "1"])
def test_formula_rejects_bad_features(value):
    with pytest.raises(SearchError):
        final_score({"coverage": value, "cosine": 0.4, "retrieval_prior": 0.5, "type_match": 1})


def candidate(text, rank, cid="c1", block="b", start=0):
    return {"text": text, "retrieval_rank": rank, "candidate_id": cid,
            "start_char": start, "end_char": start + len(text), "block_id": block}


def test_candidate_features_include_all_terms_and_normalize_rank():
    question = prepare_question("Модель модель обучение данные")
    a, b = rank_candidates([candidate("модель обучение другое", 2), candidate("посторонний", 1, "c2")], question)
    assert a["coverage"] == pytest.approx(2 / 3)
    assert a["cosine"] == pytest.approx(3 / math.sqrt(18))
    assert a["retrieval_prior"] == 0.5
    assert a["matched_terms"] == ["модель", "обучение"]
    assert not b["matched_terms"] and b["cosine"] == 0
    assert select_answers([b], min_coverage=0) == []
    with pytest.raises(SearchError):
        rank_candidates([candidate("модель", True)], question)


@pytest.mark.parametrize(("text", "kind", "value"), [
    ("2022 году", "date", 1), ("Слоёв 3.", "date", 0), ("Версия 2.0.1", "quantity", 1),
    ("BM25", "quantity", 0), ("Это определение.", "definition", 1), ("Потому что нет.", "reason", 1),
    ("Сначала счёт.", "process", 1), ("В отличие от другого.", "comparison", 1),
])
def test_type_hints(text, kind, value):
    assert matches_type(text, kind) == value


def test_redundancy_keeps_distinct_sources_and_does_not_change_ids():
    small = candidate("слово", 1)
    pair = candidate("слово и контекст", 1, "c2")
    other = candidate("слово", 1, "c3", "other")
    ranked = rank_candidates([pair, other, small], prepare_question("слово"))
    assert [row["candidate_id"] for row in ranked] == ["c1", "c3", "c2"]
    assert [row["candidate_id"] for row in select_answers(ranked)] == ["c1", "c3"]
    assert [row["rank"] for row in select_answers(ranked, 1)] == [1]
    with pytest.raises(SearchError):
        select_answers(ranked, True)


@pytest.mark.parametrize("algorithm,tokenizer", [("tfidf", "basic"), ("bm25", "stem")])
def test_ask_cli_keeps_exact_source_and_reports_features(tmp_path, capsys, algorithm, tokenizer):
    structure, chunks = make_page(tmp_path, ["OCR — это чтение\nстрок с изображения.  Он не исправляет слова."], 17)
    output = tmp_path / "результат.json"
    original = [path.read_bytes() for path in (structure, chunks)]
    args = ["ask", "--chunks", str(chunks), "--question", "Что такое OCR?", "--algorithm", algorithm,
            "--tokenizer", tokenizer, "--top-answers", "1", "--output", str(output)]
    assert main(args) == 0
    console = capsys.readouterr().out
    assert "оценка релевантности" in console and "Строки: l1_0, l1_1" in console
    report = json.loads(output.read_bytes())
    item, = report["answers"]
    assert item["text"] == "OCR — это чтение\nстрок с изображения."
    block, = json.loads(original[0])["blocks"]
    assert block["text"][item["start_char"]:item["end_char"]] == item["text"]
    assert len(item["line_ids"]) == 2 and item["line_region_bbox"] == [0, 100, 101, 119]
    assert item["final_score"] == pytest.approx(final_score(item))
    assert main([*args[:-1], str(structure)]) == 1
    alias = tmp_path / "alias.json"
    alias.symlink_to(chunks)
    assert main([*args[:-1], str(alias)]) == 1
    assert main(args) == 1
    assert [path.read_bytes() for path in (structure, chunks)] == original


@pytest.mark.parametrize(("question", "reason"), [
    ("Неведомая рыба", "no_retrieval_results"), ("Что и как?", "no_informative_terms"),
    ("Когда OCR запустит неземную навигацию?", "not_enough_overlap"),
])
def test_no_answer_cases(question, reason):
    report = answer_question(FIXTURES / "page_chunks.json", question)
    assert report["status"] == "no_suitable_candidate" and report["reason"] == reason
    assert report["answers"] == []


@pytest.mark.parametrize("options", [
    ["--algorithm", "other"], ["--tokenizer", "other"], ["--top-answers", "-1"],
    ["--top-k", "0"], ["--top-k", "1.5"], ["--structure", "missing.json"],
])
def test_ask_cli_errors_are_not_reported_as_empty_answers(capsys, options):
    assert main(["ask", "--chunks", str(FIXTURES / "page_chunks.json"), "--question", "Что такое OCR?", *options]) == 1
    assert "Traceback" not in capsys.readouterr().err


def test_ask_help(capsys):
    with pytest.raises(SystemExit) as result:
        main(["ask", "--help"])
    assert result.value.code == 0
    assert "--top-answers" in capsys.readouterr().out
