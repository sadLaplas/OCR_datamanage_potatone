import copy
import json

import pytest

from docmanage.page_structure import PageStructureError, build_page_structure, read_page_json, save_page_json
from docmanage.text_blocks import group_text_lines


def inputs(texts=(" первая  ", "вторая", "третья")):
    lines = [{"line_id": f"line_{i}", "bbox": [10, i * 15, 100, i * 15 + 10], "text": text} for i, text in enumerate(texts)]
    page = {"source_image": "page.png", "plain_text": "\n".join(texts), "lines": lines, "failed_lines": []}
    groups = {"source_image": "page.png", "blocks": group_text_lines(lines)}
    return page, groups


@pytest.mark.parametrize("texts", [("одна",), ("первая", "вторая"), ("", "", "русский 😀")])
def test_structure_preserves_all_data(texts):
    page, groups = inputs(texts)
    before = copy.deepcopy((page, groups))
    result = build_page_structure(page, groups)
    assert result["plain_text"] == page["plain_text"]
    assert [line for block in result["blocks"] for line in block["lines"]] == page["lines"]
    assert (page, groups) == before


def test_multiple_blocks_and_status():
    page, _ = inputs()
    page["lines"][0]["status"] = "recognized"
    groups = {"blocks": group_text_lines(page["lines"], gap_factor=0.1)}
    result = build_page_structure(page, groups)
    assert result["block_count"] == 3
    assert result["blocks"][0]["lines"][0]["status"] == "recognized"


@pytest.mark.parametrize("damage", ["missing", "duplicate_line", "duplicate_block", "lost", "order", "text", "bbox", "image", "copy"])
def test_structure_rejects_inconsistent_inputs(damage):
    page, groups = inputs()
    block = groups["blocks"][0]
    if damage == "missing":
        block["line_ids"][0] = "unknown"
    elif damage == "duplicate_line":
        page["lines"][1]["line_id"] = page["lines"][0]["line_id"]
    elif damage == "duplicate_block":
        groups["blocks"].append(copy.deepcopy(block))
    elif damage == "lost":
        groups["blocks"] = []
    elif damage == "order":
        block["line_ids"].reverse()
    elif damage == "text":
        block["text"] += "!"
    elif damage == "bbox":
        block["bbox"] = [0, 0, 20, 5]
    elif damage == "image":
        groups["source_image"] = "another.png"
    else:
        block["lines"] = []
    with pytest.raises(PageStructureError):
        build_page_structure(page, groups)


@pytest.mark.parametrize("bbox", [[0, 0, 0, 1], [0, 0, float("nan"), 1], [0, 0, float("inf"), 1], [0, 0, 1.2, 2], [0, 0, 1], [False, 0, 1, 2]])
def test_structure_rejects_invalid_coordinates(bbox):
    page, groups = inputs()
    page["lines"][0]["bbox"] = bbox
    with pytest.raises(PageStructureError):
        build_page_structure(page, groups)


def test_paths_are_relative_to_json_and_files_unchanged(tmp_path):
    page, groups = inputs()
    folder = tmp_path / "папка с пробелом"
    folder.mkdir()
    text_path, blocks_path = folder / "текст.json", folder / "блоки.json"
    groups["source_page_text"] = "текст.json"
    for path, data in ((text_path, page), (blocks_path, groups)):
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    originals = [text_path.read_bytes(), blocks_path.read_bytes()]
    result = build_page_structure(read_page_json(text_path), read_page_json(blocks_path), page_text_path=text_path, page_blocks_path=blocks_path)
    save_page_json(result, folder / "page_structure.json")
    assert originals == [text_path.read_bytes(), blocks_path.read_bytes()]
    assert json.loads((folder / "page_structure.json").read_text())["plain_text"] == page["plain_text"]
    groups["source_page_text"] = "other.json"
    with pytest.raises(PageStructureError, match="другому"):
        build_page_structure(page, groups, page_text_path=text_path, page_blocks_path=blocks_path)


def test_failed_lines_and_original_plain_text_are_preserved():
    page, groups = inputs()
    page["plain_text"] = "  исходное представление\n\n"
    page["failed_lines"] = [{"line_id": "bad", "error": "не читается"}]
    result = build_page_structure(page, groups)
    assert result["failed_lines"] == page["failed_lines"]
    assert result["plain_text"] == page["plain_text"]


def test_same_line_cannot_belong_to_different_blocks():
    page, groups = inputs()
    duplicate = copy.deepcopy(groups["blocks"][0])
    duplicate["block_id"] = "other"
    groups["blocks"].append(duplicate)
    with pytest.raises(PageStructureError, match="повторно"):
        build_page_structure(page, groups)


@pytest.mark.parametrize("field", ["line_count", "recognized_line_count", "failed_line_count"])
def test_inconsistent_counts_are_rejected(field):
    page, groups = inputs()
    page[field] = 99
    with pytest.raises(PageStructureError, match="Счетчик"):
        build_page_structure(page, groups)


def test_failed_line_cannot_be_marked_as_recognized():
    page, groups = inputs()
    page["failed_lines"] = [{"line_id": page["lines"][0]["line_id"], "error": "ошибка"}]
    with pytest.raises(PageStructureError, match="Ошибочная строка"):
        build_page_structure(page, groups)


def test_empty_page_preserves_errors_without_inventing_blocks():
    page = {"lines": [], "plain_text": "", "line_count": 1, "failed_lines": [{"line_id": "bad", "error": "ошибка"}]}
    result = build_page_structure(page, {"blocks": []})
    assert result["line_count"] == 0
    assert result["blocks"] == []
    assert result["failed_lines"] == page["failed_lines"]


def test_relative_image_remains_resolvable_after_moving_output(tmp_path):
    page, groups = inputs()
    text_path = tmp_path / "input" / "page_text.json"
    blocks_path = tmp_path / "input" / "page_blocks.json"
    result = build_page_structure(page, groups, page_text_path=text_path, page_blocks_path=blocks_path)
    assert result["source_image"] == str(tmp_path / "input" / "page.png")


def test_invalid_source_path_is_a_readable_error():
    page, groups = inputs()
    page["source_image"] = "bad\x00path"
    with pytest.raises(PageStructureError):
        build_page_structure(page, groups)


def test_failed_write_does_not_leave_partial_json(tmp_path, monkeypatch):
    from pathlib import Path

    path = tmp_path / "partial.json"
    original_open = Path.open

    class BrokenWriter:
        def __enter__(self):
            self.file = original_open(path, "x", encoding="utf-8")
            return self

        def write(self, data):
            self.file.write(data[:3])
            raise OSError("disk full")

        def __exit__(self, *args):
            self.file.close()

    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: BrokenWriter())
    with pytest.raises(PageStructureError, match="сохранить"):
        save_page_json({"text": "данные"}, path)
    assert not path.exists()
