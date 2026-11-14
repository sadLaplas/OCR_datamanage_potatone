from __future__ import annotations

from pathlib import Path

from .page_structure import PageStructureError, build_page_structure, read_page_json, save_page_json


class TextChunkingError(PageStructureError):
    pass


def split_text(text: str, max_chars: int = 500) -> list[tuple[int, int]]:
    if type(max_chars) is not int or max_chars <= 0:
        raise TextChunkingError("Максимальный размер фрагмента должен быть целым числом больше нуля.")
    if not isinstance(text, str):
        raise TextChunkingError("Текст блока должен быть строкой.")
    ranges = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            # Разделитель остается в конце фрагмента; длинное слово режем по лимиту.
            separator = text.rfind("\n", start, end)
            if separator < start:
                separator = text.rfind(" ", start, end)
            if separator >= start:
                end = separator + 1
        ranges.append((start, end))
        start = end
    return ranges


def line_ranges(lines: list[dict]) -> list[tuple[str, int, int]]:
    ranges = []
    cursor = 0
    for index, line in enumerate(lines):
        # Соединяющий перевод строки принадлежит предыдущей строке, в том числе пустой.
        end = cursor + len(line["text"]) + int(index < len(lines) - 1)
        ranges.append((line["line_id"], cursor, end))
        cursor = end
    return ranges


def chunk_page_structure(structure: dict, max_chars: int = 500) -> list[dict]:
    split_text("", max_chars)
    if not isinstance(structure, dict) or not isinstance(structure.get("blocks"), list):
        raise TextChunkingError("В структуре страницы нужен список blocks.")
    if type(structure.get("block_count")) is not int or structure["block_count"] != len(structure["blocks"]):
        raise TextChunkingError("Число блоков в структуре не совпало с данными.")
    all_lines = []
    for block in structure["blocks"]:
        if not isinstance(block, dict) or not isinstance(block.get("lines"), list):
            raise TextChunkingError("У блока нужен список исходных строк.")
        all_lines.extend(block["lines"])
    # Повторно используем проверки текста, геометрии и связей при чтении готовой структуры.
    build_page_structure(
        {"lines": all_lines, "plain_text": structure.get("plain_text", ""), "failed_lines": structure.get("failed_lines", [])},
        structure,
    )
    if type(structure.get("line_count")) is not int or structure["line_count"] != len(all_lines):
        raise TextChunkingError("Число строк в структуре не совпало с данными.")
    chunks = []
    for block in structure["blocks"]:
        spans = line_ranges(block["lines"])
        for start, end in split_text(block["text"], max_chars):
            chunks.append({
                "chunk_id": f"chunk_{len(chunks) + 1:04d}",
                "block_id": block["block_id"],
                "start_char": start,
                "end_char": end,
                "line_ids": [line_id for line_id, left, right in spans if left < end and start < right],
                "text": block["text"][start:end],
            })
    validate_chunks(structure, chunks, max_chars)
    return chunks


def validate_chunks(structure: dict, chunks: list[dict], max_chars: int) -> None:
    split_text("", max_chars)
    blocks = {block["block_id"]: block for block in structure["blocks"]}
    block_order = {block_id: index for index, block_id in enumerate(blocks)}
    last_block_index = -1
    cursors = dict.fromkeys(blocks, 0)
    seen_ids = set()
    for chunk in chunks:
        block_id = chunk["block_id"]
        if block_id not in blocks or chunk["chunk_id"] in seen_ids:
            raise TextChunkingError("У фрагмента неверный или повторяющийся идентификатор.")
        seen_ids.add(chunk["chunk_id"])
        start, end = chunk["start_char"], chunk["end_char"]
        if type(start) is not int or type(end) is not int:
            raise TextChunkingError("Границы фрагмента должны быть целыми числами.")
        if block_order[block_id] < last_block_index:
            raise TextChunkingError("Порядок фрагментов не совпал с порядком блоков.")
        last_block_index = block_order[block_id]
        text = blocks[block_id]["text"]
        if start != cursors[block_id] or not start < end <= len(text) or end - start > max_chars:
            raise TextChunkingError("Границы фрагментов содержат пропуск или перекрытие.")
        if chunk["text"] != text[start:end]:
            raise TextChunkingError("Текст фрагмента не совпал с исходным срезом.")
        expected_ids = [line_id for line_id, left, right in line_ranges(blocks[block_id]["lines"]) if left < end and start < right]
        if chunk.get("line_ids") != expected_ids:
            raise TextChunkingError("Ссылки фрагмента на исходные строки неверны.")
        cursors[block_id] = end
    if any(cursors[key] != len(block["text"]) for key, block in blocks.items()):
        raise TextChunkingError("Фрагменты не покрывают весь текст блока.")


def prepare_page_text(
    page_text_path: str | Path,
    page_blocks_path: str | Path,
    output_dir: str | Path | None = None,
    max_chars: int = 500,
) -> tuple[Path, Path, int, int]:
    try:
        text_path = Path(page_text_path).expanduser().resolve()
        blocks_path = Path(page_blocks_path).expanduser().resolve()
        directory = Path(output_dir).expanduser().resolve() if output_dir is not None else text_path.parent
    except (OSError, ValueError, RuntimeError) as error:
        raise PageStructureError("Не получилось обработать путь к файлам страницы.") from error
    structure = build_page_structure(
        read_page_json(text_path), read_page_json(blocks_path),
        page_text_path=text_path, page_blocks_path=blocks_path,
    )
    chunks = chunk_page_structure(structure, max_chars)
    structure_path = directory / "page_structure.json"
    chunks_path = directory / "page_chunks.json"
    # Проверяем оба назначения до записи, чтобы повторный запуск не смешивал результаты.
    for path in (structure_path, chunks_path):
        if path.resolve() in {text_path, blocks_path} or path.exists():
            raise PageStructureError(f"Нельзя перезаписывать существующий файл: {path}")
    chunk_payload = {
        "schema_version": 1,
        "source_structure": str(structure_path),
        "chunk_count": len(chunks),
        "max_chars": max_chars,
        "chunks": chunks,
    }
    for key in ("page_id", "document_id"):
        if key in structure:
            chunk_payload[key] = structure[key]
    save_page_json(structure, structure_path)
    try:
        save_page_json(chunk_payload, chunks_path)
    except PageStructureError:
        # При сбое второго сохранения не оставляем половину результата команды.
        try:
            structure_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return structure_path, chunks_path, structure["block_count"], len(chunks)
