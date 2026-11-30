import math
from pathlib import Path

import pytest

from docmanage.bm25_search import Bm25Index, bm25_idf
from docmanage.search_corpus import SearchCorpus, tokenize
from docmanage.tfidf_search import SearchError


def corpus_for(texts, mode="basic"):
    chunks = tuple(
        {"chunk_id": str(i), "block_id": f"b{i}", "line_ids": [f"l{i}"],
         "start_char": 0, "end_char": len(text), "text": text, "tokens": tokenize(text, mode)}
        for i, text in enumerate(texts)
    )
    return SearchCorpus(Path("chunks.json"), {}, chunks, (), None, mode)


def test_idf_and_scores_match_hand_calculation():
    index = Bm25Index(corpus_for(["python python данные", "python обучение", "таблица данные", "!?"]))
    assert index.indexed_chunk_count == 3
    assert index.average_length == pytest.approx(7 / 3)
    common, rare = math.log(1.6), math.log(8 / 3)
    assert index.idf == pytest.approx({"python": common, "данные": common, "обучение": rare, "таблица": rare})
    first, second = index.search("python")
    assert [first["chunk_id"], second["chunk_id"]] == ["0", "1"]
    assert first["score"] == pytest.approx(common * 140 / 107)
    assert second["score"] == pytest.approx(common * 140 / 131)
    result = {row["chunk_id"]: row["score"] for row in index.search("python обучение")}
    assert result["1"] == pytest.approx((common + rare) * 140 / 131)
    assert result["1"] > 1


def test_saturation_for_equal_length_documents():
    index = Bm25Index(corpus_for(["а х х х", "а а х х", "а а а х"]))
    high, middle, low = [row["score"] for row in index.search("а")]
    assert 0 < high - middle < middle - low
    assert index.idf["а"] == pytest.approx(math.log(8 / 7))


def test_length_effect_and_k1_zero():
    corpus = corpus_for(["а один два три", "а"])
    assert [row["chunk_id"] for row in Bm25Index(corpus, b=1).search("а")] == ["1", "0"]
    for options in ({"b": 0}, {"k1": 0, "b": 1}):
        first, second = Bm25Index(corpus, **options).search("а")
        assert [first["chunk_id"], second["chunk_id"]] == ["0", "1"]
        assert first["score"] == second["score"] == pytest.approx(math.log(6 / 5))


@pytest.mark.parametrize("param", [
    {"k1": -1}, {"k1": math.nan}, {"k1": math.inf}, {"k1": "1"}, {"k1": True},
    {"k1": 10 ** 350}, {"b": -0.1}, {"b": 1.01}, {"b": math.nan}, {"b": math.inf},
    {"b": "1"}, {"b": False},
])
def test_rejects_bad_parameters(param):
    with pytest.raises(SearchError):
        Bm25Index(corpus_for([]), **param)


@pytest.mark.parametrize("df,count", [({"а": 0}, 2), ({"а": 3}, 2), ({}, -1)])
def test_bad_document_frequencies(df, count):
    with pytest.raises(SearchError):
        bm25_idf(df, count)


def test_scores_remain_finite_for_large_finite_parameter():
    index = Bm25Index(corpus_for(["а а один два три четыре", "а"]), k1=1.7e308, b=1)
    assert all(math.isfinite(row["score"]) for row in index.search("а"))


@pytest.mark.parametrize("texts", [[], ["…"], ["текст"]])
def test_small_corpora(texts):
    index = Bm25Index(corpus_for(texts))
    assert index.average_length == len(index.search("текст")) == int(texts == ["текст"])
    assert index.search("") == index.search("?!") == index.search("неизвестный") == []


def test_query_mode_unique_terms_limit_and_sources():
    corpus = corpus_for(["Моделей OCR", "Модель OCR", "Тест"], "stem")
    index = Bm25Index(corpus)
    results = index.search("модель")
    assert index.search("Модели модель неизвестное", 99) == results
    assert [row["chunk_id"] for row in results] == ["0", "1"]
    assert index.search("модель", 1) == results[:1]
    assert "неизвестное" not in index.idf
    assert {key: results[0][key] for key in corpus.chunks[0] if key != "tokens"} == {
        key: value for key, value in corpus.chunks[0].items() if key != "tokens"
    }
    results[0]["line_ids"].clear()
    assert index.search("модель")[0]["line_ids"] == corpus.chunks[0]["line_ids"] == ["l0"]
    with pytest.raises(SearchError):
        index.search("модель", top_k=True)
