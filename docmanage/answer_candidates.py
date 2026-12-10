from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .page_structure import PageStructureError, check_bbox, read_page_json, save_page_json
from .search import resolve_reference, source_structure_path, validate_chunk_sources
from .search_corpus import INVALID_UNICODE, SOURCE_FIELDS, SearchCorpus, load_search_corpus, read_page_index, valid_id
from .sentence_spans import has_content, sentence_spans, trimmed_span
from .text_chunking import line_ranges, split_text
from .tfidf_search import SearchError


MAX_CANDIDATE_CHARS = 600
MAX_CANDIDATES = 100


@dataclass(frozen=True, slots=True)
class AnswerSource:
    corpus: SearchCorpus
    structure_path: Path
    metadata: dict
    blocks: dict[str, dict]
    line_spans: dict[str, list[tuple[str, int, int]]]
    protected_paths: tuple[Path, ...]
    page_index: int | None = None


def read_answer_json(path: Path) -> dict:
    try:
        if not path.is_file():
            raise PageStructureError(f"Файл не найден: {path}")
        return read_page_json(path)
    except (OSError, PageStructureError, RecursionError) as error:
        raise SearchError(f"Не удалось прочитать JSON: {path}") from error


def load_answer_source(
    chunks: str | Path, structure: str | Path | None = None, tokenizer: str = "basic",
) -> AnswerSource:
    corpus = load_search_corpus(chunks, tokenizer)
    reference = source_structure_path(corpus)
    path = resolve_reference(Path.cwd() / "_", str(structure)) if structure is not None else reference
    if path is None:
        raise SearchError("Укажите файл структуры страницы.")
    if reference is not None and reference != path:
        raise SearchError("Фрагменты ссылаются на другую структуру страницы.")
    page = read_answer_json(path)
    if "schema_version" in page and (type(page["schema_version"]) is not int or page["schema_version"] != 1):
        raise SearchError("Версия структуры страницы не поддерживается.")
    positions = {index for index in (read_page_index(page), corpus.page_index) if index is not None}
    if len(positions) > 1:
        raise SearchError("Номера страниц в структуре и фрагментах не совпали.")
    validate_chunk_sources(corpus, page, path)
    blocks, spans, seen_lines = {}, {}, set()
    for block in page["blocks"]:
        block_id = block["block_id"]
        if not valid_id(block_id) or INVALID_UNICODE.search(block["text"]):
            raise SearchError("В структуре страницы неверный блок.")
        lines = block.get("lines")
        if (not isinstance(lines, list) or any(
            not isinstance(line, dict) or not valid_id(line.get("line_id"))
            or not isinstance(line.get("text"), str) for line in lines
        ) or "\n".join(line["text"] for line in lines) != block["text"]):
            raise SearchError(f"В блоке {block_id} неверный список строк.")
        ids = [line["line_id"] for line in lines]
        if len(set(ids)) != len(ids) or seen_lines.intersection(ids) or block.get("line_ids", ids) != ids:
            raise SearchError(f"В блоке {block_id} неверные идентификаторы строк.")
        for line in lines:
            if "bbox" in line:
                try:
                    check_bbox(line["bbox"])
                except PageStructureError as error:
                    raise SearchError(f"Неверные координаты строки {line['line_id']}.") from error
        seen_lines.update(ids)
        blocks[block_id], spans[block_id] = block, line_ranges(lines)
    for key, count in (("block_count", len(blocks)), ("line_count", len(seen_lines))):
        if key in page and (type(page[key]) is not int or page[key] != count):
            raise SearchError(f"Счётчик {key} не совпал со структурой.")

    metadata = {}
    for key in ("page_id", "document_id", "source_image"):
        values = [(path, page.get(key)), (corpus.path, corpus.source.get(key))]
        values.extend((corpus.path, chunk.get(key)) for chunk in corpus.chunks)
        known = set()
        for owner, value in values:
            if value is None or (key == "source_image" and value == ""):
                continue
            if not valid_id(value):
                raise SearchError(f"Неверное поле источника: {key}.")
            known.add(str(resolve_reference(owner, value)) if key == "source_image" else value)
        if len(known) > 1:
            raise SearchError(f"Источники не совпали: {key}.")
        if known:
            metadata[key] = known.pop()
    protected = [corpus.path, path]
    for key in ("source_page_text", "source_page_blocks"):
        if valid_id(page.get(key)):
            protected.append(resolve_reference(path, page[key]))
    if "source_image" in metadata:
        protected.append(Path(metadata["source_image"]))
    return AnswerSource(corpus, path, metadata, blocks, spans, tuple(protected), next(iter(positions), None))


def positive_int(value: int, label: str) -> None:
    if type(value) is not int or value < 1:
        raise SearchError(f"{label}: нужно целое число больше нуля.")


def validate_retrieval(
    source: AnswerSource, report: dict, owner: Path, *, preserve_ranks: bool = False,
) -> dict[str, list[tuple[int, dict]]]:
    if not isinstance(report, dict) or not isinstance(report.get("results"), list):
        raise SearchError("В результатах поиска нужен список results.")
    results = report["results"]
    if "result_count" in report and (type(report["result_count"]) is not int or report["result_count"] != len(results)):
        raise SearchError("Число результатов поиска не совпало со списком.")
    expected_paths = {"source_chunks": source.corpus.path, "source_structure": source.structure_path}
    for key, expected in expected_paths.items():
        if key in report and (not valid_id(report[key]) or resolve_reference(owner, report[key]) != expected):
            raise SearchError(f"Результаты поиска ссылаются на другой источник: {key}.")
    for key, value in source.metadata.items():
        actual = report.get(key, value)
        if key == "source_image" and valid_id(actual):
            actual = str(resolve_reference(owner, actual))
        if actual != value:
            raise SearchError(f"Источник результата поиска не совпал: {key}.")
    chunks = {chunk["chunk_id"]: chunk for chunk in source.corpus.chunks}
    found = defaultdict(list)
    seen = set()
    previous_rank = 0
    for position, result in enumerate(results, start=1):
        if not isinstance(result, dict) or not valid_id(result.get("chunk_id")):
            raise SearchError("В результате поиска нужен chunk_id.")
        chunk_id = result["chunk_id"]
        if chunk_id not in chunks or chunk_id in seen:
            raise SearchError(f"Неизвестный или повторный фрагмент: {chunk_id}.")
        seen.add(chunk_id)
        chunk = chunks[chunk_id]
        rank = result.get("rank") if preserve_ranks else result.get("rank", position)
        if type(rank) is not int or rank <= previous_rank or (not preserve_ranks and rank != position):
            raise SearchError("Позиции результатов поиска не совпали с их порядком.")
        previous_rank = rank
        for key in ("block_id", "start_char", "end_char", "text", "line_ids", *SOURCE_FIELDS):
            if key not in chunk and key not in result:
                continue
            if key in SOURCE_FIELDS and key not in result:
                continue
            value = result.get(key)
            if type(value) is not type(chunk.get(key)) or value != chunk.get(key):
                raise SearchError(f"Поисковый результат {chunk_id} не совпал с фрагментом: {key}.")
        found[chunk["block_id"]].append((rank, chunk))
    return found


def candidate_ranges(text: str, limit: int):
    spans = sentence_spans(text)
    for i, (start, end) in enumerate(spans):
        if end - start <= limit:
            yield start, end, "single_sentence"
        else:
            for left, right in split_text(text[start:end], limit):
                yield *trimmed_span(text, start + left, start + right), "sentence_fragment"
        if i + 1 < len(spans) and spans[i + 1][1] - start <= limit:
            yield start, spans[i + 1][1], "sentence_pair"


def candidate_line_refs(source: AnswerSource, block_id: str, start: int, end: int) -> tuple[list[str], list[int] | None]:
    ids = [line_id for line_id, left, right in source.line_spans[block_id]
           if left < right and left < end and start < right]
    included = set(ids)
    boxes = [line.get("bbox") for line in source.blocks[block_id]["lines"] if line["line_id"] in included]
    if not boxes or any(box is None for box in boxes):
        return ids, None
    columns = list(zip(*boxes))
    return ids, [min(columns[0]), min(columns[1]), max(columns[2]), max(columns[3])]


def extract_candidates(
    source: AnswerSource, retrieval: dict, *, max_candidate_chars: int = MAX_CANDIDATE_CHARS,
    max_candidates: int = MAX_CANDIDATES, retrieval_path: Path | None = None, preserve_ranks: bool = False,
) -> dict:
    positive_int(max_candidate_chars, "Длина кандидата")
    positive_int(max_candidates, "Число кандидатов")
    owner = retrieval_path or source.corpus.path
    hits = validate_retrieval(source, retrieval, owner, preserve_ranks=preserve_ranks)
    candidates = []
    order = {block_id: i for i, block_id in enumerate(source.blocks)}
    for block_id, chunks in hits.items():
        block = source.blocks[block_id]
        text = block["text"]
        for start, end, kind in candidate_ranges(text, max_candidate_chars):
            # Сверяем пересечение с исходным текстом, а не с поисковыми токенами.
            linked = [(rank, chunk["chunk_id"]) for rank, chunk in chunks
                      if (left := max(start, chunk["start_char"])) < (right := min(end, chunk["end_char"]))
                      and has_content(text[left:right])]
            if not linked:
                continue
            ids, bbox = candidate_line_refs(source, block_id, start, end)
            row = {
                **source.metadata, "candidate_type": kind, "block_id": block_id,
                "start_char": start, "end_char": end, "text": text[start:end], "line_ids": ids,
                "source_chunk_ids": [chunk_id for _, chunk_id in linked], "retrieval_rank": linked[0][0],
            }
            if bbox is not None:
                row["line_region_bbox"] = bbox
            candidates.append(row)
    candidates.sort(key=lambda row: (row["retrieval_rank"], order[row["block_id"]],
                                     row["start_char"], row["end_char"]))
    total = len(candidates)
    candidates = candidates[:max_candidates]
    for rank, row in enumerate(candidates, 1):
        row["candidate_id"] = f"candidate_{rank:04d}"
    return {
        "schema_version": 1, "question": retrieval.get("query"), **source.metadata,
        "source_chunks": str(source.corpus.path), "source_structure": str(source.structure_path),
        "retrieval_algorithm": retrieval.get("algorithm"), "retrieval_result_count": len(retrieval["results"]),
        "candidate_count": len(candidates), "candidate_count_before_limit": total,
        "truncated_candidate_count": total - len(candidates), "max_candidate_chars": max_candidate_chars,
        "max_candidates": max_candidates, "candidates": candidates,
    }


def save_answer_json(report: dict, output: str | Path, protected: tuple[Path, ...]) -> None:
    try:
        path = Path(output).expanduser()
        if path.resolve() in protected:
            raise SearchError("Нельзя записать результат поверх исходного файла.")
        save_page_json(report, path)
    except (PageStructureError, OSError, RuntimeError) as error:
        raise SearchError(f"Не удалось сохранить результат: {error}") from error


def extract_answer_candidates(
    chunks: str | Path, retrieval: dict | str | Path, *, structure: str | Path | None = None,
    output: str | Path | None = None, max_candidate_chars: int = MAX_CANDIDATE_CHARS,
    max_candidates: int = MAX_CANDIDATES,
) -> dict:
    source = load_answer_source(chunks, structure)
    path = None if isinstance(retrieval, dict) else resolve_reference(Path.cwd() / "_", str(retrieval))
    report = extract_candidates(
        source, retrieval if path is None else read_answer_json(path), retrieval_path=path,
        max_candidate_chars=max_candidate_chars, max_candidates=max_candidates,
    )
    if output is not None:
        save_answer_json(report, output, source.protected_paths + ((path,) if path else ()))
    return report
