import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from docmanage.text_blocks import BlockGroupingError, group_page_blocks, group_text_lines


def line(line_id="a", bbox=None, text="строка"):
    return {"line_id": line_id, "bbox": bbox or [20, 40, 500, 70], "text": text}


def test_nearby_lines_and_short_last_line_keep_text_and_geometry():
    lines = [line(), line("b", [25, 78, 510, 108], ""), line("c", [30, 114, 90, 144], "конец")]
    original = copy.deepcopy(lines)
    blocks = group_text_lines(lines)
    assert len(blocks) == 1
    assert blocks[0]["bbox"] == [20, 40, 510, 144]
    assert blocks[0]["line_ids"] == ["a", "b", "c"]
    assert blocks[0]["text"] == "строка\n\nконец"
    assert blocks[0]["lines"] == original
    assert lines == original
    assert blocks == group_text_lines(lines)


def test_single_line_and_status_are_preserved():
    source = line()
    source["status"] = "recognized"
    block = group_text_lines([source])[0]
    assert block["bbox"] == source["bbox"]
    assert block["lines"][0]["status"] == "recognized"


@pytest.mark.parametrize("bbox", [[20, 160, 500, 190], [600, 78, 900, 108]])
def test_gap_or_horizontal_distance_splits_blocks(bbox):
    assert len(group_text_lines([line(), line("b", bbox)])) == 2


def test_vertical_overlap_is_allowed():
    assert len(group_text_lines([line(), line("b", [20, 65, 400, 95])])) == 1


def test_gap_factor_changes_grouping():
    lines = [line(), line("b", [20, 90, 500, 120])]
    assert len(group_text_lines(lines, 0.5)) == 2
    assert len(group_text_lines(lines, 0.8)) == 1


def test_six_lines_form_two_blocks_without_losses():
    lines = [line(str(i), [20, y, 400, y + 20], str(i)) for i, y in enumerate([0, 25, 50, 140, 165, 190])]
    blocks = group_text_lines(lines)
    assert [block["line_ids"] for block in blocks] == [["0", "1", "2"], ["3", "4", "5"]]
    assert [block["bbox"] for block in blocks] == [[20, 0, 400, 70], [20, 140, 400, 210]]
    assert [item for block in blocks for item in block["lines"]] == lines


def test_input_cannot_be_overwritten(tmp_path):
    source = tmp_path / "page_blocks.json"
    source.write_text(json.dumps({"lines": [line()]}))
    before = source.read_bytes()
    with pytest.raises(BlockGroupingError, match="исходный файл"):
        group_page_blocks(source)
    assert source.read_bytes() == before


@pytest.mark.parametrize("factor", [0, -1, float("nan"), float("inf"), "0.7", True, None])
def test_invalid_gap_factor(factor):
    with pytest.raises(BlockGroupingError):
        group_text_lines([line()], factor)


@pytest.mark.parametrize("bbox", [[0, 0, 0, 10], [0, 10, 20, 0], [0, 0, 1], [0, 0, float("inf"), 10], [0, 0, float("nan"), 10], [0, 0, "20", 10], [False, 0, 20, 10]])
def test_invalid_geometry(bbox):
    with pytest.raises(BlockGroupingError):
        group_text_lines([line(bbox=bbox)])


@pytest.mark.parametrize("lines", [[], None, {}, [None], [line(), line()], [dict(line(), text=42)], [dict(line(), line_id="")]])
def test_invalid_lines(lines):
    with pytest.raises(BlockGroupingError):
        group_text_lines(lines)


def test_files_keep_original_and_failed_lines(tmp_path):
    source = tmp_path / "page_text.json"
    payload = {"lines": [line()], "failed_lines": [{"line_id": "bad", "error": "ошибка"}]}
    source.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    before = source.read_bytes()
    result = group_page_blocks(source)
    saved = json.loads(result.read_text(encoding="utf-8"))
    assert saved["blocks"][0]["text"] == "строка"
    assert saved["failed_lines"] == payload["failed_lines"]
    assert source.read_bytes() == before
    with pytest.raises(BlockGroupingError, match="уже существует"):
        group_page_blocks(source)


@pytest.mark.parametrize("content", ["{", "[]", "{}", '{"lines": []}', '{"lines": [{"line_id":"a", "text":"текст", "bbox":[0,0,0,10]}]}'])
def test_cli_errors_do_not_save_result(tmp_path, content):
    source = tmp_path / "page_text.json"
    source.write_text(content, encoding="utf-8")
    result = subprocess.run([sys.executable, "-m", "docmanage", "group-blocks", str(source), "--output", str(tmp_path / "out")], capture_output=True, text=True)
    assert result.returncode == 1
    assert "Не получилось объединить строки" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "out" / "page_blocks.json").exists()


def test_cli_success_and_help(tmp_path):
    source = tmp_path / "page_text.json"
    source.write_text(json.dumps({"lines": [line(), line("b", [20, 160, 480, 190], "вторая")]}), encoding="utf-8")
    result = subprocess.run([sys.executable, "-m", "docmanage", "group-blocks", str(source)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    saved = json.loads((tmp_path / "page_blocks.json").read_text())
    assert saved["block_count"] == 2
    assert saved["blocks"][1]["text"] == "вторая"
    assert {path.name for path in tmp_path.iterdir()} == {"page_text.json", "page_blocks.json"}
    help_result = subprocess.run([sys.executable, "-m", "docmanage", "group-blocks", "--help"], capture_output=True, text=True)
    assert help_result.returncode == 0
    assert "--gap-factor" in help_result.stdout


def test_missing_input_and_unwritable_output(tmp_path):
    with pytest.raises(BlockGroupingError):
        group_page_blocks(tmp_path / "missing.json")
    with pytest.raises(BlockGroupingError):
        group_page_blocks(tmp_path)
    source = tmp_path / "page_text.json"
    source.write_text(json.dumps({"lines": [line()]}))
    output = tmp_path / "file"
    output.write_text("занято", encoding="utf-8")
    with pytest.raises(BlockGroupingError, match="сохранить"):
        group_page_blocks(source, output)
