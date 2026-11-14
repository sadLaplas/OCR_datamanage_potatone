import copy
import json
import subprocess
import sys

import pytest

from docmanage.page_structure import PageStructureError, build_page_structure
from docmanage.text_blocks import group_text_lines
from docmanage.text_chunking import TextChunkingError, chunk_page_structure, prepare_page_text, split_text, validate_chunks


def structure_for(texts):
    lines = [{"line_id": f"line_{i}", "bbox": [0, i * 15, 100, i * 15 + 10], "text": text} for i, text in enumerate(texts)]
    page = {"source_image": "page.png", "lines": lines, "plain_text": "\n".join(texts)}
    blocks = {"source_image": "page.png", "blocks": group_text_lines(lines)}
    return build_page_structure(page, blocks)


@pytest.mark.parametrize("text", ["", "а", "abcd", "abcde", "длинноеслово" * 100, "а\n\nб\n", "  несколько   пробелов  ", " \t \n ", "Русский English 😀 e\u0301\r\n漢字"])
@pytest.mark.parametrize("limit", [1, 4, 20, 500])
def test_all_characters_and_boundaries_are_preserved(text, limit):
    structure = structure_for([text])
    original = copy.deepcopy(structure)
    chunks = chunk_page_structure(structure, limit)
    assert "".join(chunk["text"] for chunk in chunks) == text
    cursor = 0
    for chunk in chunks:
        assert chunk["start_char"] == cursor
        assert 0 < chunk["end_char"] - cursor <= limit
        assert text[cursor:chunk["end_char"]] == chunk["text"]
        assert chunk["line_ids"] == ["line_0"]
        cursor = chunk["end_char"]
    assert cursor == len(text)
    assert structure == original
    assert chunks == chunk_page_structure(structure, limit)


def test_short_and_exact_limit_texts_stay_in_one_chunk():
    assert split_text("а\nб", 3) == [(0, 3)]
    assert split_text("а б", 10) == [(0, 3)]
    assert split_text("12345", 4) == [(0, 4), (4, 5)]


def test_boundary_prefers_newline_then_space():
    assert split_text("а\nб вгде", 6)[0] == (0, 2)
    assert split_text("аб вгде", 4)[0] == (0, 3)
    assert split_text("абвгде", 4)[0] == (0, 4)


@pytest.mark.parametrize("limit", [0, -1, True, False, 1.5, "500", None])
def test_invalid_limit(limit):
    with pytest.raises(TextChunkingError):
        chunk_page_structure(structure_for(["текст"]), limit)


def test_line_ids_cover_only_intersected_lines():
    chunks = chunk_page_structure(structure_for(["аб", "вг"]), 3)
    assert [(chunk["text"], chunk["line_ids"]) for chunk in chunks] == [("аб\n", ["line_0"]), ("вг", ["line_1"])]
    chunks = chunk_page_structure(structure_for(["", "а", ""]), 1)
    assert [(chunk["text"], chunk["line_ids"]) for chunk in chunks] == [("\n", ["line_0"]), ("а", ["line_1"]), ("\n", ["line_1"])]


def test_multiple_blocks_never_mix():
    structure = structure_for(["первый", "второй"])
    first, second = structure["blocks"][0]["lines"]
    structure["blocks"] = group_text_lines([first, second], 0.1)
    structure["block_count"] = 2
    chunks = chunk_page_structure(structure, 3)
    assert [chunk["chunk_id"] for chunk in chunks] == [f"chunk_{i:04d}" for i in range(1, len(chunks) + 1)]
    for block in structure["blocks"]:
        selected = [chunk for chunk in chunks if chunk["block_id"] == block["block_id"]]
        assert "".join(chunk["text"] for chunk in selected) == block["text"]
        assert all(chunk["line_ids"] == block["line_ids"] for chunk in selected)


def test_broken_structure_and_chunk_invariants_are_rejected():
    structure = structure_for(["abcdef"])
    chunks = chunk_page_structure(structure, 3)
    chunks[1]["start_char"] = 2
    with pytest.raises(TextChunkingError, match="перекрытие"):
        validate_chunks(structure, chunks, 3)
    structure["blocks"][0]["text"] = "другой текст"
    with pytest.raises(PageStructureError):
        chunk_page_structure(structure)


def write_inputs(tmp_path):
    structure = structure_for([" первая  ", "вторая 😀"])
    page = {"source_image": "page.png", "plain_text": structure["plain_text"], "lines": [line for block in structure["blocks"] for line in block["lines"]]}
    blocks = {"source_image": "page.png", "source_page_text": "текст страницы.json", "blocks": structure["blocks"]}
    text_path, blocks_path = tmp_path / "текст страницы.json", tmp_path / "блоки.json"
    for path, payload in ((text_path, page), (blocks_path, blocks)):
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return text_path, blocks_path


def test_prepare_saves_both_files_and_preserves_inputs(tmp_path):
    text_path, blocks_path = write_inputs(tmp_path)
    originals = [text_path.read_bytes(), blocks_path.read_bytes()]
    structure_path, chunks_path, blocks, count = prepare_page_text(text_path, blocks_path, max_chars=4)
    saved = json.loads(structure_path.read_text())
    chunks = json.loads(chunks_path.read_text())
    assert blocks == saved["block_count"]
    assert count == chunks["chunk_count"] == len(chunks["chunks"])
    assert chunks["source_structure"] == str(structure_path)
    assert originals == [text_path.read_bytes(), blocks_path.read_bytes()]
    assert len(list(tmp_path.iterdir())) == 4
    with pytest.raises(PageStructureError, match="перезаписывать"):
        prepare_page_text(text_path, blocks_path)


def test_invalid_limit_does_not_create_files(tmp_path):
    text_path, blocks_path = write_inputs(tmp_path)
    output = tmp_path / "out"
    with pytest.raises(TextChunkingError):
        prepare_page_text(text_path, blocks_path, output, 0)
    assert not output.exists()


def test_cli_success_and_help(tmp_path):
    text_path, blocks_path = write_inputs(tmp_path)
    output = tmp_path / "новая папка"
    command = [sys.executable, "-m", "docmanage", "prepare-page-text", "--page-text", str(text_path), "--page-blocks", str(blocks_path), "--output", str(output), "--max-chars", "4"]
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    chunks = json.loads((output / "page_chunks.json").read_text())
    assert "Найдено блоков: 1" in result.stdout
    assert f"Получено фрагментов: {chunks['chunk_count']}" in result.stdout
    assert all(len(chunk["text"]) <= 4 for chunk in chunks["chunks"])
    help_result = subprocess.run([sys.executable, "-m", "docmanage", "prepare-page-text", "--help"], capture_output=True, text=True)
    assert help_result.returncode == 0
    assert "--page-text" in help_result.stdout and "--max-chars" in help_result.stdout


@pytest.mark.parametrize("problem", ["missing_text", "missing_blocks", "corrupt", "output_file", "geometry", "max_chars"])
def test_cli_errors_are_readable_and_do_not_save_outputs(tmp_path, problem):
    text_path, blocks_path = write_inputs(tmp_path)
    output = tmp_path / "out"
    if problem == "missing_text":
        text_path = tmp_path / "нет.json"
    elif problem == "missing_blocks":
        blocks_path = tmp_path / "нет.json"
    elif problem == "corrupt":
        text_path.write_text("{")
    elif problem == "output_file":
        output.write_text("занято", encoding="utf-8")
    elif problem == "geometry":
        data = json.loads(text_path.read_text())
        data["lines"][0]["bbox"] = [0, 0, 0, 0]
        text_path.write_text(json.dumps(data))
    result = subprocess.run([sys.executable, "-m", "docmanage", "prepare-page-text", "--page-text", str(text_path), "--page-blocks", str(blocks_path), "--output", str(output), "--max-chars", "0" if problem == "max_chars" else "4"], capture_output=True, text=True)
    assert result.returncode == 1
    assert "Не получилось подготовить текст страницы" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (output / "page_structure.json").exists()


def test_chunk_validation_rejects_false_line_reference():
    structure = structure_for(["аб", "вг"])
    chunks = chunk_page_structure(structure, 3)
    chunks[0]["line_ids"] = ["line_1"]
    with pytest.raises(TextChunkingError):
        validate_chunks(structure, chunks, 3)


def test_second_write_failure_removes_only_new_result(tmp_path, monkeypatch):
    from docmanage import text_chunking

    text_path, blocks_path = write_inputs(tmp_path)
    output = tmp_path / "out"
    original_save = text_chunking.save_page_json

    def fail_second(payload, path):
        if path.name == "page_chunks.json":
            raise PageStructureError("Не удалось записать второй файл")
        original_save(payload, path)

    monkeypatch.setattr(text_chunking, "save_page_json", fail_second)
    with pytest.raises(PageStructureError):
        prepare_page_text(text_path, blocks_path, output)
    assert not (output / "page_structure.json").exists()
    assert text_path.exists() and blocks_path.exists()


def test_randomized_texts_keep_exact_content_and_line_ids():
    import random

    rng = random.Random(17016)
    for _ in range(300):
        texts = ["".join(rng.choice("абв English 😀e\u0301 \t\r\n") for _ in range(rng.randrange(60))) for _ in range(rng.randint(1, 5))]
        structure = structure_for(texts)
        limit = rng.randint(1, 30)
        chunks = chunk_page_structure(structure, limit)
        text = "\n".join(texts)
        assert "".join(chunk["text"] for chunk in chunks) == text
        offsets = []
        cursor = 0
        for i, source in enumerate(texts):
            end = cursor + len(source) + int(i < len(texts) - 1)
            offsets.append((f"line_{i}", cursor, end))
            cursor = end
        for chunk in chunks:
            start, end = chunk["start_char"], chunk["end_char"]
            assert text[start:end] == chunk["text"] and end - start <= limit
            assert chunk["line_ids"] == [name for name, a, b in offsets if start < b and a < end]
