import json
import math

import pytest

from docmanage.search_corpus import load_search_corpus
from docmanage.tfidf_search import (
    SearchError, TfidfIndex, cosine_similarity, document_frequency, dot_product,
    inverse_document_frequency, term_frequency, tfidf_vector, vector_norm,
)


def test_tf_uses_all_tokens():
    tf = term_frequency(("python", "python", "данные", "анализ"))
    assert tf == pytest.approx({"python": 0.5, "данные": 0.25, "анализ": 0.25})
    assert sum(tf.values()) == pytest.approx(1.0)
    assert term_frequency(()) == {}


def test_df_and_smoothed_idf():
    df = document_frequency([("python", "python", "данные"), ("python", "обучение"), ("таблица", "данные")])
    assert df == {"python": 2, "данные": 2, "обучение": 1, "таблица": 1}
    idf = inverse_document_frequency(df, 3)
    assert idf == pytest.approx({
        "python": 1.2876820724517808, "данные": 1.2876820724517808,
        "обучение": 1.6931471805599454, "таблица": 1.6931471805599454,
    })
    assert inverse_document_frequency({"python": 3}, 3) == {"python": 1.0}
    assert inverse_document_frequency({}, 0) == {}


@pytest.mark.parametrize(("df", "count"), [({}, -1), ({"a": 0}, 2), ({"a": 3}, 2)])
def test_invalid_document_frequencies(df, count):
    with pytest.raises(SearchError, match="размером корпуса"):
        inverse_document_frequency(df, count)


def test_tfidf_keeps_known_weights_and_uses_full_query_length():
    weights = tfidf_vector(("a", "a", "b", "unknown"), {"a": 1.5, "b": 2.0})
    assert weights == pytest.approx({"a": 0.75, "b": 0.5})
    assert all(math.isfinite(value) and value > 0 for value in weights.values())


@pytest.mark.parametrize(("left", "right", "dot", "cosine"), [
    ({"a": 1, "b": 2}, {"a": 1, "b": 2}, 5, 1),
    ({"a": 1, "b": 2}, {"a": 2, "b": 4}, 10, 1),
    ({"a": 1}, {"b": 1}, 0, 0),
    ({"a": 1, "b": 2}, {"a": 3}, 3, 1 / math.sqrt(5)),
    ({"a": 1}, {}, 0, 0),
    ({}, {}, 0, 0),
    ({"a": 0}, {"a": 1}, 0, 0),
])
def test_cosine_is_symmetric(left, right, dot, cosine):
    assert dot_product(left, right) == pytest.approx(dot)
    assert cosine_similarity(left, right) == pytest.approx(cosine)
    assert cosine_similarity(right, left) == pytest.approx(cosine)


def test_norm():
    assert vector_norm({"a": 3, "b": 4}) == pytest.approx(5)
    assert vector_norm({}) == 0


def make_corpus(tmp_path, texts):
    chunks = [
        {"chunk_id": f"c{i}", "block_id": f"b{i}", "start_char": 0, "end_char": len(text),
         "text": text, "line_ids": [f"line_{i}"]}
        for i, text in enumerate(texts)
    ]
    path = tmp_path / "page_chunks.json"
    path.write_text(json.dumps({"chunks": chunks, "page_id": "p1"}), encoding="utf-8")
    return load_search_corpus(path)


def test_search_ranks_with_same_index_and_keeps_original_fields(tmp_path):
    corpus = make_corpus(tmp_path, ["  ОБЪЁМ Python  ", "Python", "данные", "…"])
    index = TfidfIndex(corpus)
    assert index.indexed_chunk_count == 3
    assert index.idf["python"] == pytest.approx(1.2876820724517808)
    both = index.search("объем PYTHON", 99)
    assert [item["chunk_id"] for item in both] == ["c0", "c1"]
    assert [item["rank"] for item in both] == [1, 2]
    assert both[0]["score"] == pytest.approx(1.0)
    assert {key: value for key, value in both[0].items() if key not in {"rank", "score"}} == {
        key: value for key, value in corpus.chunks[0].items() if key != "tokens"
    }
    both[0]["line_ids"].clear()
    assert index.search("python неизвестное", 1)[0]["chunk_id"] == "c1"
    assert index.search("объем")[0]["line_ids"] == corpus.chunks[0]["line_ids"] == ["line_0"]
    assert index.search("несовпадение") == index.search("") == index.search("...") == []
    assert "неизвестное" not in index.idf


def test_equal_scores_keep_corpus_order(tmp_path):
    index = TfidfIndex(make_corpus(tmp_path, ["Python", "Python", "Python данные"]))
    assert [item["chunk_id"] for item in index.search("Python")] == ["c0", "c1", "c2"]
    assert index.search("Python") == index.search("Python")


@pytest.mark.parametrize("limit", [True, False, 0, -1, 1.2, "1", None])
def test_top_k_is_positive_integer(tmp_path, limit):
    with pytest.raises(SearchError, match="больше нуля"):
        TfidfIndex(make_corpus(tmp_path, [])).search("a", limit)


@pytest.mark.parametrize("texts", [[], ["!?"], ["текст"]])
def test_small_or_empty_corpus(tmp_path, texts):
    index = TfidfIndex(make_corpus(tmp_path, texts))
    matches = index.search("текст")
    assert len(matches) == index.indexed_chunk_count == int(texts == ["текст"])
    if matches:
        assert matches[0]["score"] == pytest.approx(1)
