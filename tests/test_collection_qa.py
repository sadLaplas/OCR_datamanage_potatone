import json

import pytest

from docmanage.answer_ranking import prepare_question
from docmanage.cli import main
from docmanage.collection_qa import answer_collection, collection_candidates, collection_ranked, verified_citation
from docmanage.collection_search import build_collection_index
from docmanage.ranker_evaluation import evaluate_answer_ranker
from docmanage.tfidf_search import SearchError
from tests.test_document_collection import create_collection, create_document
from tests.test_ranker_inference import trained


@pytest.fixture
def library(tmp_path):
    a = create_document(tmp_path / "a", "A", [("page", 1, ["Словарь проекта."]),
                                              ("next", 2, ["Модель содержит четыре скрытых слоя."])], 4)
    b = create_document(tmp_path / "b", "B", [("page", 1, ["Модель содержит шесть скрытых слоёв."]),
                                              ("next", None, ["Терминал сохраняет журнал."])])
    return create_collection(tmp_path, a, b)


def test_conflicting_quotes_are_independent_and_keep_global_rank(library):
    question = "Сколько скрытых слоёв содержит модель?"
    report = answer_collection(library, question)
    assert len(report["answers"]) == 2
    by_document = {row["document_id"]: row for row in report["answers"]}
    assert by_document["A"]["text"] == "Модель содержит четыре скрытых слоя."
    assert by_document["B"]["text"] == "Модель содержит шесть скрытых слоёв."
    assert by_document["A"]["page_number"] == 2 and by_document["B"]["page_number"] == 1
    assert by_document["A"]["block_id"] == by_document["B"]["block_id"] == "block_0001"
    assert len({row["candidate_id"] for row in report["answers"]}) == 2
    assert {row["retrieval_rank"] for row in report["answers"]} == {1, 2}
    for row in report["answers"]:
        assert row["retrieval_prior"] == 1 / row["retrieval_rank"]
        cite = row["citation"]
        assert cite["line_ids"] == ["line_0001"] and cite["line_region_bbox"] == [0, 20, 100, 30]
        assert cite["source_chunk_keys"] == [[row["document_id"], row["page_id"], "chunk_0001"]]
    assert answer_collection(library, question) == report
    assert answer_collection(library, question, top_answers=1)["answer_count"] == 1


def test_scope_and_empty_result_do_not_use_nearby_pages(library):
    one = answer_collection(library, "Что сохраняет терминал?", document_ids=["B"])
    assert one["answers"][0]["page_id"] == "next" and one["answers"][0]["citation"]["page_number"] is None
    assert answer_collection(library, "Что сохраняет терминал?", document_ids=["A"])["answers"] == []
    assert answer_collection(library, "Что сохраняет терминал?", page_keys=[("B", "page")])["answers"] == []
    assert answer_collection(library, "Что и как?")["reason"] == "no_informative_terms"


def test_extractor_reconstructs_one_span_across_chunks_but_not_across_pages(tmp_path):
    text = "Система распознаёт символы при обработке " + "длинных изображений " * 4 + "из учебного архива."
    a = create_document(tmp_path / "a", "A", [("p", 1, [text]), ("q", 2, ["Текст другой страницы."])])
    path = create_collection(tmp_path, a)
    index = build_collection_index(path)
    q = prepare_question("Система распознаёт символы длинных изображений архива")
    _, candidates, _ = collection_candidates(index, q, 5)
    row, = collection_ranked(candidates, q)
    assert row["text"] == text and len(row["source_chunk_ids"]) == 2
    assert row["start_char"] == 0 and row["end_char"] == len(text)
    assert verified_citation(index, row)["page_number"] == 1


@pytest.mark.parametrize("changes", [
    {"document_id": "wrong"}, {"page_id": "wrong"}, {"block_id": "wrong"}, {"text": "Подмена"},
    {"start_char": False}, {"page_number": 77}, {"source_chunk_ids": ["unknown"]},
    {"line_ids": []}, {"line_region_bbox": [1, 2, 3, 4]}, {"source_structure": "/another.json"},
])
def test_citation_rejects_bad_sources_and_coordinates(library, changes):
    question = "Сколько скрытых слоёв содержит модель?"
    row = answer_collection(library, question)["answers"][0]
    index = build_collection_index(library)
    assert verified_citation(index, row) == row["citation"]
    with pytest.raises(SearchError):
        verified_citation(index, {**row, **changes})


def test_equal_text_same_coordinates_not_collapsed(tmp_path):
    paths = [create_document(tmp_path / doc, doc, [("p", 1, ["OCR распознаёт символы."])]) for doc in ("A", "B")]
    report = answer_collection(create_collection(tmp_path, *paths), "OCR распознаёт символы?")
    assert [(row["document_id"], row["start_char"]) for row in report["answers"]] == [("A", 0), ("B", 0)]


def test_cli_citations_and_existing_files(library, tmp_path, capsys):
    output = tmp_path / "ответ.json"
    base = ["ask", "--collection", str(library), "--document", "A", "--question", "Сколько скрытых слоёв содержит модель?"]
    assert main([*base, "--output", str(output)]) == 0
    assert "[1] Учебный A, стр. 2" in capsys.readouterr().out
    report = json.loads(output.read_bytes())
    assert report["answers"][0]["citation"]["document_id"] == "A"
    assert main([*base, "--output", str(library)]) == 1
    assert main([*base, "--structure", "wrong.json"]) == 1
    assert main([*base, "--ranker", "neural"]) == 1


def test_neural_collection_uses_checked_weights_and_warns(library, trained, tmp_path):
    _, data, weights = trained
    evaluate_answer_ranker(data, weights, tmp_path / "ranker_report.json")
    report = answer_collection(library, "Сколько скрытых слоёв содержит модель?", ranker="neural",
                               ranker_checkpoint=weights)
    assert report["ranker"]["experimental"] and report["ranker"]["threshold_scope"] == "single_page_dev"
    assert any("Экспериментальный режим" in text for text in report["warnings"])
    assert all("neural_score" in row and row["citation"] for row in report["answers"])
    with pytest.raises(SearchError, match="настройками обучения"):
        answer_collection(library, "Модель?", ranker="neural", ranker_checkpoint=weights, top_k=10)
