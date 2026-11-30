import json

import pytest

from docmanage.search_corpus import SearchCorpusError, load_search_corpus, tokenize


def make_chunk(chunk_id, text, start=0):
    return {
        "chunk_id": chunk_id, "block_id": "block_1", "line_ids": ["line_1"],
        "start_char": start, "end_char": start + len(text), "text": text,
    }


def test_load_preserves_source_order_text_and_bytes(tmp_path):
    text = "  Объём, PYTHON 3.11 e\u0301\n"
    records = [make_chunk("chunk_9", text), make_chunk("chunk_1", "Строка", len(text))]
    source = {"source_structure": "структура.json", "source_image": "page.png", "page_id": "p1"}
    path = tmp_path / "фрагменты страницы.json"
    path.write_text(json.dumps({**source, "chunk_count": 2, "chunks": records}, ensure_ascii=False), encoding="utf-8")
    original = path.read_bytes()
    corpus = load_search_corpus(path)
    assert corpus.path == path
    assert corpus.source == source
    assert corpus.chunks == (
        {**source, **records[0], "tokens": ("объем", "python", "3", "11", "é")},
        {**source, **records[1], "tokens": ("строка",)},
    )
    assert corpus == load_search_corpus(path)
    assert path.read_bytes() == original


def test_unsearchable_chunks_are_kept_and_marked(tmp_path):
    path = tmp_path / "page_chunks.json"
    records = [make_chunk(str(i), text) for i, text in enumerate(("", "  ", "\n", "…!_—"))]
    path.write_text(json.dumps({"chunks": records}), encoding="utf-8")
    corpus = load_search_corpus(path)
    assert corpus.excluded_chunk_ids == ("0", "1", "2", "3")
    assert [chunk["text"] for chunk in corpus.chunks] == ["", "  ", "\n", "…!_—"]
    assert all(chunk["tokens"] == () for chunk in corpus.chunks)


@pytest.mark.parametrize(("text", "expected"), [
    ("Python, PYTHON! Данные.", ("python", "python", "данные")),
    ("DATA model", ("data", "model")),
    ("Ёлка, объем; ОБЪЁМ!", ("елка", "объем", "объем")),
    ("машинно-обучаемый DOC_2026", ("машинно", "обучаемый", "doc", "2026")),
    ("OCR2 Python 3.11", ("ocr2", "python", "3", "11")),
    ("", ()),
    (" \t\n", ()),
    ("…!?_", ()),
])
def test_tokenize(text, expected):
    assert tokenize(text) == expected


@pytest.mark.parametrize("name", ["missing.json", "."])
def test_path_must_be_existing_file(tmp_path, name):
    with pytest.raises(SearchCorpusError, match="Нужен файл"):
        load_search_corpus(tmp_path / name)


@pytest.mark.parametrize("content", [b"{", b"\xff", b"[]", b"{}", b'{"chunks": {}}'])
def test_rejects_bad_json_or_root(tmp_path, content):
    path = tmp_path / "chunks.json"
    path.write_bytes(content)
    with pytest.raises(SearchCorpusError):
        load_search_corpus(path)


@pytest.mark.parametrize(("key", "value"), [
    ("chunk_id", None), ("chunk_id", " "), ("block_id", None), ("text", 3),
    ("start_char", -1), ("start_char", True), ("end_char", 2), ("end_char", 4.0),
    ("line_ids", "line_1"), ("line_ids", ["line_1", "line_1"]), ("text", "\ud800"),
])
def test_rejects_bad_chunk_fields(tmp_path, key, value):
    path = tmp_path / "chunks.json"
    chunk = make_chunk("chunk_1", "тест")
    if value is None:
        del chunk[key]
    else:
        chunk[key] = value
    path.write_text(json.dumps({"chunks": [chunk]}), encoding="utf-8")
    with pytest.raises(SearchCorpusError, match="Фрагмент 1"):
        load_search_corpus(path)


@pytest.mark.parametrize("extra", [{"chunk_count": 1}, {"chunk_count": True}, {"schema_version": 2}, {"max_chars": 1}])
def test_rejects_bad_metadata(tmp_path, extra):
    path = tmp_path / "chunks.json"
    chunks = [make_chunk("first", "тест"), make_chunk("second", "текст")]
    path.write_text(json.dumps({"chunks": chunks, **extra}), encoding="utf-8")
    with pytest.raises(SearchCorpusError):
        load_search_corpus(path)


def test_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "chunks.json"
    path.write_text(json.dumps({"chunks": [make_chunk("one", "a"), make_chunk("one", "b")]}), encoding="utf-8")
    with pytest.raises(SearchCorpusError, match="Повторяется"):
        load_search_corpus(path)
