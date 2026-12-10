import copy
import json
import random

import pytest

from docmanage.answer_candidates import extract_answer_candidates, extract_candidates, load_answer_source
from docmanage.page_structure import save_page_json
from docmanage.search import search_page_chunks
from docmanage.sentence_spans import sentence_spans
from docmanage.text_chunking import line_ranges, split_text
from docmanage.tfidf_search import SearchError


@pytest.mark.parametrize(("text", "expected"), [
    ("", []), (" \n\t ", []), ("...?!", []),
    ("  Привет.  Второе без точки  ", ["Привет.", "Второе без точки"]),
    ("Are you sure?! Yes!", ["Are you sure?!", "Yes!"]),
    ("Python 3.11. Версия 2.0.1, число 3.14.", ["Python 3.11.", "Версия 2.0.1, число 3.14."]),
    ("На рис. 2, табл. 4 и стр. 8 есть примеры, т. е. пояснения. Далее", [
        "На рис. 2, табл. 4 и стр. 8 есть примеры, т. е. пояснения.", "Далее",
    ]),
    ("Use samples, e.g. OCR and i.e. variants. Done.", ["Use samples, e.g. OCR and i.e. variants.", "Done."]),
    ("«Верно!» (Точно?) Текст\nс переносом.", ["«Верно!»", "(Точно?)", "Текст\nс переносом."]),
    ("Раз. Раз. Раз", ["Раз.", "Раз.", "Раз"]),
    ("длинный текст " * 400, [("длинный текст " * 400).rstrip()]),
])
def test_sentence_spans_preserve_text_and_positions(text, expected):
    spans = sentence_spans(text)
    assert [text[start:end] for start, end in spans] == expected
    assert spans == sentence_spans(text)
    assert all(0 <= start < end <= len(text) for start, end in spans)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    assert "".join(char for part in expected for char in part if char.isalnum()) == "".join(
        char for char in text if char.isalnum()
    )


def make_page(root, texts, limit=500):
    structure = root / "page_structure.json"
    chunks = root / "page_chunks.json"
    blocks, records = [], []
    for i, text in enumerate(texts, 1):
        lines = [
            {"line_id": f"l{i}_{j}", "text": line, "bbox": [j, i * 100 + j * 10, 100 + j, i * 100 + j * 10 + 9]}
            for j, line in enumerate(text.split("\n"))
        ]
        block = {"block_id": f"b{i}", "text": text, "lines": lines, "line_ids": [line["line_id"] for line in lines]}
        blocks.append(block)
        for start, end in split_text(text, limit):
            records.append({
                "chunk_id": f"c{len(records) + 1}", "block_id": block["block_id"],
                "start_char": start, "end_char": end, "text": text[start:end],
                "line_ids": [line_id for line_id, left, right in line_ranges(lines) if left < end and start < right],
            })
    save_page_json({"blocks": blocks, "page_id": "p1"}, structure)
    save_page_json({"source_structure": structure.name, "chunks": records, "max_chars": limit}, chunks)
    return structure, chunks


def assert_original_spans(source, report):
    for item in report["candidates"]:
        text = source.blocks[item["block_id"]]["text"]
        start, end = item["start_char"], item["end_char"]
        assert 0 <= start < end <= len(text)
        assert text[start:end] == item["text"]
        assert any(char.isalnum() for char in item["text"])


def test_reconstructs_sentences_pairs_and_geometry(tmp_path):
    text = "Первое определение\nс примером.  Второе пояснение."
    structure, chunks = make_page(tmp_path, [text, "Сторонний блок."], 17)
    original = [p.read_bytes() for p in (structure, chunks)]
    retrieval = search_page_chunks(chunks, "определение примером", 8)
    before = copy.deepcopy(retrieval)
    source = load_answer_source(chunks)
    report = extract_candidates(source, retrieval)
    assert_original_spans(source, report)
    a, b = report["candidates"]
    assert a["text"] == "Первое определение\nс примером."
    assert a["line_ids"] == ["l1_0", "l1_1"] and a["line_region_bbox"] == [0, 100, 101, 119]
    assert a["source_chunk_ids"] == [row["chunk_id"] for row in retrieval["results"]]
    assert a["retrieval_rank"] == 1 and a["page_id"] == "p1"
    assert b["text"] == text and b["candidate_type"] == "sentence_pair"
    assert extract_candidates(source, retrieval) == report
    assert extract_candidates(source, retrieval, max_candidates=1)["truncated_candidate_count"] == 1
    assert retrieve_round_trip(tmp_path, chunks, retrieval) == report
    assert retrieval == before and [p.read_bytes() for p in (structure, chunks)] == original


def retrieve_round_trip(root, chunks, retrieval):
    saved = root / "search_results.json"
    output = root / "answer_candidates.json"
    save_page_json(retrieval, saved)
    report = extract_answer_candidates(chunks, saved, output=output)
    assert json.loads(output.read_bytes()) == report
    for path in (chunks, saved, output):
        with pytest.raises(SearchError):
            extract_answer_candidates(chunks, saved, output=path)
    return report


def test_identical_text_at_distinct_positions_is_not_deduplicated(tmp_path):
    _, chunks = make_page(tmp_path, ["Одинаковый. Одинаковый.", "Одинаковый."])
    report = extract_answer_candidates(chunks, search_page_chunks(chunks, "одинаковый"))
    singles = [item for item in report["candidates"] if item["candidate_type"] == "single_sentence"]
    assert {(item["block_id"], item["start_char"]) for item in singles} == {("b1", 0), ("b1", 12), ("b2", 0)}


def test_long_and_empty_candidates(tmp_path):
    _, chunks = make_page(tmp_path, ["слово " * 14 + "окончание.", "!?"])
    source = load_answer_source(chunks)
    query = search_page_chunks(chunks, "слово")
    report = extract_candidates(source, query, max_candidate_chars=9)
    assert_original_spans(source, report)
    assert report["candidate_count"] > 4
    assert all(row["candidate_type"] == "sentence_fragment" and len(row["text"]) <= 9
               for row in report["candidates"])
    assert extract_candidates(source, search_page_chunks(chunks, "несуществующее"))["candidates"] == []


@pytest.mark.parametrize("changes", [
    {"chunk_id": "absent"}, {"block_id": "b2"}, {"start_char": True},
    {"end_char": 200}, {"text": "Подмена"}, {"line_ids": ["unknown"]}, {"rank": 0},
])
def test_retrieval_cannot_forge_provenance(tmp_path, changes):
    _, chunks = make_page(tmp_path, ["Текст."])
    retrieval = search_page_chunks(chunks, "текст")
    retrieval["results"][0].update(changes)
    with pytest.raises(SearchError):
        extract_answer_candidates(chunks, retrieval)


def test_inconsistent_or_missing_sources_fail(tmp_path):
    structure, chunks = make_page(tmp_path, ["Данные."])
    query = search_page_chunks(chunks, "данные")
    with pytest.raises(SearchError, match="другую структуру"):
        extract_answer_candidates(chunks, query, structure=tmp_path / "another.json")
    structure.unlink()
    with pytest.raises(SearchError, match="Не удалось прочитать"):
        extract_answer_candidates(chunks, query)
    save_page_json({"blocks": []}, structure)
    with pytest.raises(SearchError, match="не совпал"):
        extract_answer_candidates(chunks, query)


def test_rejects_duplicate_line_ids_even_without_retrieval_hits(tmp_path):
    structure, chunks = make_page(tmp_path, ["Одна строка.\nВторая строка."])
    page = json.loads(structure.read_bytes())
    page["blocks"][0]["lines"][1]["line_id"] = "l1_0"
    structure.write_text(json.dumps(page), encoding="utf-8")
    with pytest.raises(SearchError):
        extract_answer_candidates(chunks, {"results": []})


def test_punctuation_only_overlap_does_not_create_a_candidate(tmp_path):
    _, chunks = make_page(tmp_path, ["Слово."], 5)
    record = json.loads(chunks.read_bytes())["chunks"][1]
    assert record["text"] == "."
    assert extract_answer_candidates(chunks, {"results": [record]})["candidates"] == []


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_candidate_limits(tmp_path, limit):
    _, chunks = make_page(tmp_path, ["Текст."])
    query = search_page_chunks(chunks, "текст")
    with pytest.raises(SearchError):
        extract_answer_candidates(chunks, query, max_candidate_chars=limit)


def test_seeded_cutoffs_never_change_original_spans(tmp_path):
    rng = random.Random(20)
    for i in range(24):
        root = tmp_path / str(i)
        original = "".join(rng.choice(["Данные", "Текст", "🔎 Данные", "Точка."]) + rng.choice([" ", "  ", "\n"])
                           for _ in range(12))
        structure, chunks = make_page(root, [original], rng.randint(8, 24))
        source = load_answer_source(chunks, structure)
        retrieval = search_page_chunks(chunks, "данные текст точка", 50)
        report = extract_candidates(source, retrieval, max_candidate_chars=rng.randint(9, 60))
        assert_original_spans(source, report)
