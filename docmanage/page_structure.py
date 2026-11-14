from __future__ import annotations

import copy
import json
from pathlib import Path

from .text_blocks import BlockGroupingError, validate_lines


class PageStructureError(ValueError):
    pass


def read_page_json(path: str | Path) -> dict:
    try:
        source = Path(path).expanduser().resolve()
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError, RuntimeError) as error:
        raise PageStructureError(f"Не получилось прочитать JSON: {path}") from error
    if not isinstance(payload, dict):
        raise PageStructureError(f"В JSON нужен объект: {source}")
    return payload


def check_bbox(bbox: object) -> None:
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise PageStructureError("У строки или блока неверный bbox.")
    if any(type(value) is not int or value < 0 for value in bbox):
        raise PageStructureError("Координаты должны быть целыми неотрицательными числами.")
    if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
        raise PageStructureError("У bbox должна быть положительная ширина и высота.")


def build_page_structure(
    page_text: dict,
    page_blocks: dict,
    *,
    page_text_path: Path | None = None,
    page_blocks_path: Path | None = None,
) -> dict:
    if not isinstance(page_text, dict) or not isinstance(page_blocks, dict):
        raise PageStructureError("Данные страницы и блоков должны быть объектами JSON.")
    lines = page_text.get("lines")
    if not isinstance(lines, list):
        raise PageStructureError("В странице нужен список lines.")
    if lines:
        try:
            validate_lines(lines)
        except BlockGroupingError as error:
            raise PageStructureError(str(error)) from error
        except OverflowError as error:
            raise PageStructureError("Координаты строк слишком большие.") from error
    for line in lines:
        check_bbox(line["bbox"])
    raw_blocks = page_blocks.get("blocks")
    if not isinstance(raw_blocks, list):
        raise PageStructureError("Нужен список blocks.")
    failures = page_text.get("failed_lines", [])
    if not isinstance(failures, list):
        raise PageStructureError("Поле failed_lines должно быть списком.")
    failed_ids = set()
    recognized_ids = {line["line_id"] for line in lines}
    for failure in failures:
        if not isinstance(failure, dict) or not isinstance(failure.get("line_id"), str):
            raise PageStructureError("В записи ошибки OCR нужен line_id.")
        line_id = failure["line_id"]
        if not line_id or line_id in failed_ids or line_id in recognized_ids:
            raise PageStructureError("Ошибочная строка повторяется или отмечена как распознанная.")
        failed_ids.add(line_id)
    for key, expected in (
        ("recognized_line_count", len(lines)),
        ("failed_line_count", len(failures)),
        ("line_count", len(lines) + len(failures)),
    ):
        if key in page_text and (type(page_text[key]) is not int or page_text[key] != expected):
            raise PageStructureError(f"Счетчик {key} не совпал с исходными строками.")
    if "failed_lines" in page_blocks and page_blocks["failed_lines"] != failures:
        raise PageStructureError("Сведения об ошибках OCR в файлах различаются.")
    for key in ("page_id", "document_id"):
        if key in page_text and key in page_blocks and page_text[key] != page_blocks[key]:
            raise PageStructureError(f"Файлы относятся к разным страницам: {key}.")

    def source_path(value: str, owner: Path | None) -> Path:
        try:
            path = Path(value).expanduser()
            return ((owner.resolve().parent / path) if owner is not None and not path.is_absolute() else path).resolve()
        except (OSError, ValueError, RuntimeError) as error:
            raise PageStructureError("В источнике страницы указан неверный путь.") from error

    image = page_text.get("source_image", "")
    block_image = page_blocks.get("source_image", "")
    if not isinstance(image, str) or not isinstance(block_image, str):
        raise PageStructureError("Путь к исходному изображению должен быть строкой.")
    image_path = source_path(image, page_text_path) if image else None
    block_image_path = source_path(block_image, page_blocks_path) if block_image else None
    if image_path and block_image_path and image_path != block_image_path:
        raise PageStructureError("Файлы ссылаются на разные изображения страницы.")
    reference = page_blocks.get("source_page_text")
    if reference is not None:
        if not isinstance(reference, str) or not reference:
            raise PageStructureError("Неверная ссылка source_page_text.")
        if page_text_path is not None and source_path(reference, page_blocks_path) != page_text_path.resolve():
            raise PageStructureError("Блоки относятся к другому page_text.json.")

    # Исходные строки берем по идентификатору, а не по копии из файла блоков.
    by_id = {line["line_id"]: line for line in lines}
    seen_lines: list[str] = []
    seen_blocks: set[str] = set()
    blocks = []
    for raw in raw_blocks:
        if not isinstance(raw, dict):
            raise PageStructureError("Запись блока должна быть объектом JSON.")
        block_id = raw.get("block_id")
        if not isinstance(block_id, str) or not block_id.strip() or block_id in seen_blocks:
            raise PageStructureError("У блока отсутствует или повторяется block_id.")
        seen_blocks.add(block_id)
        ids = raw.get("line_ids")
        if not isinstance(ids, list) or not ids or any(not isinstance(value, str) for value in ids):
            raise PageStructureError(f"У блока {block_id} неверный список line_ids.")
        selected = []
        for line_id in ids:
            if line_id not in by_id:
                raise PageStructureError(f"Не найдена строка {line_id}.")
            if line_id in seen_lines:
                raise PageStructureError(f"Строка {line_id} входит в блоки повторно.")
            seen_lines.append(line_id)
            selected.append(by_id[line_id])
        if raw.get("text") != "\n".join(line["text"] for line in selected):
            raise PageStructureError(f"Текст блока {block_id} не совпал с исходными строками.")
        if "lines" in raw and raw["lines"] != selected:
            raise PageStructureError(f"Копии строк блока {block_id} не совпали с исходными.")
        check_bbox(raw.get("bbox"))
        left, top, right, bottom = raw["bbox"]
        if any(not (left <= line["bbox"][0] < line["bbox"][2] <= right and top <= line["bbox"][1] < line["bbox"][3] <= bottom) for line in selected):
            raise PageStructureError(f"Bbox блока {block_id} не охватывает его строки.")
        block = copy.deepcopy(raw)
        block["lines"] = copy.deepcopy(selected)
        blocks.append(block)
    if seen_lines != [line["line_id"] for line in lines]:
        raise PageStructureError("В блоках потерялись строки или изменился их порядок.")
    if "block_count" in page_blocks and (type(page_blocks["block_count"]) is not int or page_blocks["block_count"] != len(blocks)):
        raise PageStructureError("Число блоков не совпало со списком blocks.")
    plain_text = page_text.get("plain_text", "\n".join(line["text"] for line in lines))
    if not isinstance(plain_text, str):
        raise PageStructureError("Поле plain_text должно быть строкой.")
    result = {
        "schema_version": 1,
        "source_image": str(image_path) if image_path and page_text_path else (
            str(block_image_path) if not image and block_image_path and page_blocks_path else image or block_image
        ),
        "source_page_text": str(page_text_path) if page_text_path else reference,
        "source_page_blocks": str(page_blocks_path) if page_blocks_path else None,
        "line_count": len(lines),
        "block_count": len(blocks),
        "plain_text": plain_text,
        "blocks": blocks,
        "failed_lines": copy.deepcopy(failures),
    }
    for key in ("page_id", "document_id"):
        if key in page_text:
            result[key] = copy.deepcopy(page_text[key])
        elif key in page_blocks:
            result[key] = copy.deepcopy(page_blocks[key])
    return result


def save_page_json(payload: dict, destination: Path) -> None:
    created = False
    try:
        serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x", encoding="utf-8") as file:
            created = True
            file.write(serialized)
    except FileExistsError as error:
        raise PageStructureError(f"Файл уже существует: {destination}") from error
    except (OSError, ValueError, TypeError) as error:
        # Убираем только созданный этим вызовом недописанный файл.
        if created:
            try:
                destination.unlink(missing_ok=True)
            except OSError:
                pass
        raise PageStructureError(f"Не получилось сохранить JSON: {destination}") from error
