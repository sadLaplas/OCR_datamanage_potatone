import json

import pytest

from docmanage.search_corpus import SearchCorpusError, load_search_corpus, tokenize
from docmanage.tfidf_search import TfidfIndex


@pytest.mark.parametrize(("text", "expected"), [
    ("модель Модели моделей моделью", ("модел",) * 4),
    ("обучение обучения обучением", ("обучен",) * 3),
    ("ЁЛКА ёлку", ("елка", "елку")),
    ("коды код кот вода воды", ("коды", "код", "кот", "вода", "воды")),
    ("алгоритмами алгоритма", ("алгоритм", "алгоритм")),
    ("систематическим", ("систематическ",)),
    ("", ()),
    (" \n!? ", ()),
])
def test_conservative_stems(text, expected):
    assert tokenize(text, "stem") == tokenize(text, "stem") == expected


def test_technical_names_are_unchanged_by_stemming():
    text = "Python OCR CPU GPU RTX4060 CTC BM25 TF-IDF 2026 3.11 РОБОТ2"
    expected = ("python", "ocr", "cpu", "gpu", "rtx4060", "ctc", "bm25", "tf", "idf", "2026", "3", "11", "робот2")
    assert tokenize(text) == tokenize(text, "basic") == tokenize(text, "stem") == expected


def test_search_uses_corpus_mode_and_preserves_original(tmp_path):
    path = tmp_path / "chunks.json"
    text = "Моделей для OCR"
    chunk = {"chunk_id": "c", "block_id": "b", "line_ids": ["l"], "text": text,
             "start_char": 10, "end_char": 10 + len(text)}
    path.write_text(json.dumps({"chunks": [chunk]}, ensure_ascii=False), encoding="utf-8")
    original = path.read_bytes()
    assert TfidfIndex(load_search_corpus(path)).search("модель") == []
    corpus = load_search_corpus(path, "stem")
    assert corpus.chunks[0]["tokens"] == ("модел", "для", "ocr")
    result, = TfidfIndex(corpus).search("модель")
    assert {field: result[field] for field in chunk} == chunk
    assert path.read_bytes() == original


def test_unknown_tokenizer(tmp_path):
    with pytest.raises(SearchCorpusError, match="basic или stem"):
        load_search_corpus(tmp_path / "missing.json", "other")
    with pytest.raises(SearchCorpusError):
        tokenize("", "other")
