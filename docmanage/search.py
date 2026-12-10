from __future__ import annotations

from pathlib import Path
from stat import S_ISREG

from .bm25_search import DEFAULT_B, DEFAULT_K1, Bm25Index
from .page_structure import PageStructureError, read_page_json, save_page_json
from .search_corpus import SearchCorpus, load_search_corpus, read_page_index, tokenize, valid_id
from .text_chunking import line_ranges
from .tfidf_search import SearchError, TfidfIndex, validate_top_k


def resolve_reference(owner: Path, reference: str) -> Path:
    try:
        return (owner.parent / Path(reference).expanduser()).resolve()
    except (OSError, ValueError, RuntimeError) as error:
        raise SearchError("Неверный путь к источнику фрагментов.") from error


def single_source_reference(corpus: SearchCorpus, field: str) -> Path | None:
    references = {item[field] for item in (corpus.source, *corpus.chunks) if field in item}
    paths = {resolve_reference(corpus.path, reference) for reference in references}
    if not paths:
        return None
    if len(paths) != 1:
        raise SearchError(f"Фрагменты ссылаются на разные источники: {field}.")
    return paths.pop()


def source_structure_path(corpus: SearchCorpus) -> Path | None:
    return single_source_reference(corpus, "source_structure")


def check_sources(corpus: SearchCorpus) -> Path | None:
    # При переносе достаточно файла фрагментов, но доступный источник сверяем.
    single_source_reference(corpus, "source_image")
    source_path = source_structure_path(corpus)
    if source_path is None:
        return None
    try:
        if not S_ISREG(source_path.stat().st_mode):
            raise SearchError("Источник структуры страницы должен быть файлом.")
    except FileNotFoundError:
        return source_path
    except OSError as error:
        raise SearchError("Не удалось открыть структуру страницы.") from error
    try:
        structure = read_page_json(source_path)
    except (PageStructureError, RecursionError) as error:
        raise SearchError("Не удалось прочитать структуру страницы.") from error
    validate_chunk_sources(corpus, structure, source_path)
    return source_path


def validate_chunk_sources(corpus: SearchCorpus, structure: dict, source_path: Path) -> None:
    if "schema_version" in structure and (type(structure["schema_version"]) is not int or structure["schema_version"] != 1):
        raise SearchError("Версия структуры страницы не поддерживается.")
    page_index = read_page_index(structure)
    if page_index is not None and corpus.page_index is not None and page_index != corpus.page_index:
        raise SearchError("Номера страниц в структуре и фрагментах не совпали.")
    if not isinstance(structure.get("blocks"), list):
        raise SearchError("В структуре страницы нужен список blocks.")
    blocks = {}
    spans_by_block = {}
    for block in structure["blocks"]:
        if (not isinstance(block, dict) or not isinstance(block.get("block_id"), str)
                or not isinstance(block.get("text"), str) or block["block_id"] in blocks):
            raise SearchError("В структуре страницы неверная запись блока.")
        blocks[block["block_id"]] = block

    def check_identity(metadata: dict, label: str) -> None:
        for key in ("page_id", "document_id", "source_image"):
            expected = structure.get(key)
            if expected is None or (key == "source_image" and expected == "") or key not in metadata:
                continue
            if not valid_id(expected):
                raise SearchError(f"В структуре страницы неверное поле {key}.")
            actual = metadata[key]
            if key == "source_image":
                expected = resolve_reference(source_path, expected)
                actual = resolve_reference(corpus.path, actual)
            if expected != actual:
                raise SearchError(f"Источник {label} не совпал: {key}.")

    check_identity(corpus.source, "файла фрагментов")
    for chunk in corpus.chunks:
        chunk_id = chunk["chunk_id"]
        check_identity(chunk, f"фрагмента {chunk_id}")
        block_id = chunk["block_id"]
        block = blocks.get(block_id)
        start, end = chunk["start_char"], chunk["end_char"]
        if block is None or end > len(block["text"]) or block["text"][start:end] != chunk["text"]:
            raise SearchError(f"Фрагмент {chunk_id} не совпал с текстом блока.")
        if "line_ids" in chunk:
            if block_id not in spans_by_block:
                lines = block.get("lines")
                if (not isinstance(lines, list)
                        or any(not isinstance(line, dict) or not isinstance(line.get("line_id"), str)
                               or not isinstance(line.get("text"), str) for line in lines)
                        or "\n".join(line["text"] for line in lines) != block["text"]):
                    raise SearchError(f"В блоке {block_id} неверный список строк.")
                spans_by_block[block_id] = line_ranges(lines)
            ids = [line_id for line_id, left, right in spans_by_block[block_id]
                   if start < end and left < end and start < right]
            if ids != chunk["line_ids"]:
                raise SearchError(f"Фрагмент {chunk_id} не совпал со строками блока.")


def build_search_index(
    corpus: SearchCorpus, algorithm: str, k1: float | None = None, b: float | None = None,
) -> TfidfIndex | Bm25Index:
    if algorithm == "tfidf":
        if k1 is not None or b is not None:
            raise SearchError("Параметры k1 и b используются только для BM25.")
        return TfidfIndex(corpus)
    if algorithm == "bm25":
        return Bm25Index(corpus, DEFAULT_K1 if k1 is None else k1, DEFAULT_B if b is None else b)
    raise SearchError("Неизвестный алгоритм поиска: выберите tfidf или bm25.")


def search_page_chunks(
    chunks_path: str | Path, query: str, top_k: int = 5, output: str | Path | None = None,
    *, algorithm: str = "tfidf", tokenizer: str = "basic", k1: float | None = None, b: float | None = None,
) -> dict:
    validate_top_k(top_k)
    if not query.strip():
        raise SearchError("Введите поисковый запрос.")
    tokens = tokenize(query, tokenizer)
    if not tokens:
        raise SearchError("В запросе нет слов или чисел.")

    corpus = load_search_corpus(chunks_path, tokenizer)
    source_path = check_sources(corpus)
    index = build_search_index(corpus, algorithm, k1, b)
    results = index.search_tokens(tokens, top_k)
    report = {
        "schema_version": 1,
        "algorithm": "bm25" if algorithm == "bm25" else "tfidf_cosine",
        "tokenizer": corpus.tokenizer,
        "source_chunks": str(corpus.path),
        **corpus.source,
        "query": query,
        "query_tokens": list(tokens),
        "top_k": top_k,
        "corpus_chunk_count": len(corpus.chunks),
        "indexed_chunk_count": index.indexed_chunk_count,
        "result_count": len(results),
        "results": results,
    }
    if isinstance(index, Bm25Index):
        report["parameters"] = {"k1": index.k1, "b": index.b}
    if output is not None:
        try:
            output_path = Path(output).expanduser()
            if source_path is not None and output_path.resolve() == source_path:
                raise SearchError("Нельзя сохранить результаты на месте структуры страницы.")
            # Исключительное создание не трогает входы, ссылки и старые отчёты.
            save_page_json(report, output_path)
        except (PageStructureError, OSError, RuntimeError) as error:
            raise SearchError(f"Не удалось сохранить результаты. {error}") from error
    return report
