from __future__ import annotations

import json
import logging
import math
from pathlib import Path


class BlockGroupingError(ValueError):
    pass


def group_text_lines(lines: list[dict], gap_factor: float = 0.7) -> list[dict]:
    if (
        isinstance(gap_factor, bool)
        or not isinstance(gap_factor, (int, float))
        or not math.isfinite(gap_factor)
        or gap_factor <= 0
    ):
        raise BlockGroupingError("Коэффициент расстояния должен быть положительным конечным числом.")
    validate_lines(lines)
    groups: list[list[dict]] = []

    # Сравниваем соседей в исходном порядке OCR, не переставляя строки страницы.
    for line in lines:
        if not groups or not are_neighbors(groups[-1][-1], line, gap_factor):
            groups.append([])
        groups[-1].append(line)

    blocks = []
    for index, group in enumerate(groups, start=1):
        blocks.append({
            "block_id": f"block_{index:04d}",
            "bbox": [
                min(line["bbox"][0] for line in group),
                min(line["bbox"][1] for line in group),
                max(line["bbox"][2] for line in group),
                max(line["bbox"][3] for line in group),
            ],
            "line_ids": [line["line_id"] for line in group],
            "text": "\n".join(line["text"] for line in group),
            # Сохраняем и дополнительные поля строк, включая статус, если он был.
            "lines": group,
        })
    return blocks


def validate_lines(lines: list[dict]) -> None:
    if not isinstance(lines, list):
        raise BlockGroupingError("Поле lines должно быть списком.")
    if not lines:
        raise BlockGroupingError("На странице нет строк для группировки.")
    seen_ids: set[str] = set()
    for line in lines:
        if not isinstance(line, dict):
            raise BlockGroupingError("Запись строки должна быть объектом JSON.")
        line_id = line.get("line_id")
        if not isinstance(line_id, str) or not line_id.strip():
            raise BlockGroupingError("У строки нет line_id.")
        if line_id in seen_ids:
            raise BlockGroupingError(f"Повторяется line_id: {line_id}")
        seen_ids.add(line_id)
        if not isinstance(line.get("text"), str):
            raise BlockGroupingError(f"Текст строки {line_id} должен быть строкой.")
        bbox = line.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise BlockGroupingError(f"Неверный bbox у строки {line_id}.")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in bbox
        ):
            raise BlockGroupingError(f"Координаты строки {line_id} должны быть конечными числами.")
        if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
            raise BlockGroupingError(f"Неверные границы bbox у строки {line_id}.")


def are_neighbors(previous: dict, current: dict, gap_factor: float) -> bool:
    left, top, right, bottom = previous["bbox"]
    next_left, next_top, next_right, next_bottom = current["bbox"]
    allowed_gap = ((bottom - top) + (next_bottom - next_top)) / 2 * gap_factor
    overlap = min(right, next_right) - max(left, next_left)
    # Долю пересечения считаем от короткой строки, чтобы не отрезать конец блока.
    shorter_width = min(right - left, next_right - next_left)
    return next_top - bottom <= allowed_gap and overlap >= shorter_width * 0.5


def group_page_blocks(
    page_text_path: str | Path,
    output_dir: str | Path | None = None,
    gap_factor: float = 0.7,
) -> Path:
    source = Path(page_text_path).expanduser().resolve()
    if not source.is_file():
        raise BlockGroupingError("Нужно указать существующий файл page_text.json.")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise BlockGroupingError("Не получилось прочитать JSON страницы.") from error
    if not isinstance(payload, dict):
        raise BlockGroupingError("Данные страницы должны быть объектом JSON.")
    blocks = group_text_lines(payload.get("lines"), gap_factor)
    result = {
        "source_page_text": str(source),
        "source_image": payload.get("source_image", ""),
        "block_count": len(blocks),
        "gap_factor": gap_factor,
        "blocks": blocks,
        # Ошибки OCR не превращаем в распознанные строки блоков.
        "failed_lines": payload.get("failed_lines", []),
    }
    logging.getLogger("docmanage").info("Найдено строк: %s. Найдено блоков: %s.", len(payload["lines"]), len(blocks))
    directory = Path(output_dir).expanduser().resolve() if output_dir is not None else source.parent
    destination = directory / "page_blocks.json"
    if destination == source:
        raise BlockGroupingError("Нельзя перезаписывать исходный файл страницы.")
    try:
        serialized = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        directory.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError, TypeError) as error:
        raise BlockGroupingError("Не удалось сохранить блоки в указанную папку.") from error
    try:
        # Исключаем случайную перезапись результата предыдущей группировки.
        with destination.open("x", encoding="utf-8") as file:
            file.write(serialized)
    except FileExistsError as error:
        raise BlockGroupingError("page_blocks.json уже существует. Укажите другую папку.") from error
    except (OSError, ValueError, TypeError) as error:
        raise BlockGroupingError("Не удалось сохранить page_blocks.json.") from error
    return destination
