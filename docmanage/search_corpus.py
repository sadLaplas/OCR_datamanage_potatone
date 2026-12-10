from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from unicodedata import normalize


class SearchCorpusError(ValueError):
    pass


SOURCE_FIELDS = ("source_structure", "source_image", "page_id", "document_id")
INVALID_UNICODE = re.compile(r"[\ud800-\udfff]")
RUSSIAN_WORD = re.compile(r"[а-я]+")
TOKENIZER_MODES = ("basic", "stem")
RUSSIAN_ENDINGS = (
    "иями", "ами", "ями", "ого", "его", "ыми", "ими", "ием", "ией",
    "ам", "ям", "ах", "ях", "ом", "ем", "ым", "им", "ой", "ей", "ов", "ев",
    "ие", "ия", "ию", "ый", "ий", "ая", "яя", "ое", "ее", "ые", "ью",
    "а", "я", "ы", "и", "у", "ю", "е", "о", "ь",
)


@dataclass(frozen=True, slots=True)
class SearchCorpus:
    path: Path
    source: dict[str, str]
    chunks: tuple[dict, ...]
    excluded_chunk_ids: tuple[str, ...]
    max_chars: int | None
    tokenizer: str = "basic"
    page_index: int | None = None


def stem_russian_word(token: str) -> str:
    if RUSSIAN_WORD.fullmatch(token):
        for ending in RUSSIAN_ENDINGS:
            # Снимаем только одно окончание, оставляя хотя бы четыре буквы.
            if len(token) - len(ending) >= 4 and token.endswith(ending):
                return token[:-len(ending)]
    return token


def validate_tokenizer(mode: str) -> None:
    if mode not in TOKENIZER_MODES:
        raise SearchCorpusError("Режим обработки текста: basic или stem.")


def tokenize(text: str, mode: str = "basic") -> tuple[str, ...]:
    validate_tokenizer(mode)
    # Нормализация нужна только для поиска; исходный текст не меняем.
    search_text = normalize("NFC", text.casefold()).replace("ё", "е")
    tokens = re.findall(r"[^\W_]+", search_text)
    return tuple(map(stem_russian_word, tokens)) if mode == "stem" else tuple(tokens)


def read_page_index(record: dict) -> int | None:
    index, number = record.get("page_index"), record.get("page_number")
    if ((index is not None and (type(index) is not int or index < 0))
            or (number is not None and (type(number) is not int or number < 1))
            or (index is not None and number is not None and number != index + 1)):
        raise SearchCorpusError("Номер и индекс исходной страницы неверны.")
    return index if index is not None else number - 1 if number is not None else None


def read_source(record: dict) -> dict[str, str]:
    source = {}
    for key in SOURCE_FIELDS:
        if key not in record:
            continue
        value = record[key]
        if not valid_id(value):
            raise SearchCorpusError(f"Некорректное поле {key}.")
        source[key] = value
    return source


def valid_id(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and "\x00" not in value and not INVALID_UNICODE.search(value)


def load_search_corpus(chunks_path: str | Path, tokenizer: str = "basic") -> SearchCorpus:
    validate_tokenizer(tokenizer)
    try:
        path = Path(chunks_path).expanduser().resolve()
    except (OSError, ValueError, RuntimeError) as error:
        raise SearchCorpusError("Некорректный путь к файлу с фрагментами.") from error
    try:
        if not path.is_file():
            raise FileNotFoundError
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SearchCorpusError(f"Нужен файл с фрагментами: {path}") from error
    except (OSError, ValueError, RecursionError) as error:
        raise SearchCorpusError("Не удалось прочитать JSON с фрагментами.") from error

    if not isinstance(payload, dict) or not isinstance(payload.get("chunks"), list):
        raise SearchCorpusError("В файле нужен список chunks.")
    records = payload["chunks"]
    if "schema_version" in payload and (type(payload["schema_version"]) is not int or payload["schema_version"] != 1):
        raise SearchCorpusError("Эта версия файла с фрагментами не поддерживается.")
    if "chunk_count" in payload and (type(payload["chunk_count"]) is not int or payload["chunk_count"] != len(records)):
        raise SearchCorpusError("Число фрагментов не совпало с данными.")
    limit = payload.get("max_chars")
    if "max_chars" in payload and (type(limit) is not int or limit <= 0):
        raise SearchCorpusError("Некорректное ограничение длины фрагмента.")

    chunks = []
    excluded = []
    seen = set()
    source = read_source(payload)
    identities = {key: source[key] for key in ("document_id", "page_id") if key in source}
    for number, record in enumerate(records, start=1):
        label = f"Фрагмент {number}"
        if not isinstance(record, dict):
            raise SearchCorpusError(f"{label}: нужна запись с текстом и границами.")
        for key in ("chunk_id", "block_id"):
            if not valid_id(record.get(key)):
                raise SearchCorpusError(f"{label}: нужен {key}.")
        chunk_id = record["chunk_id"]
        if chunk_id in seen:
            raise SearchCorpusError(f"Повторяется идентификатор: {chunk_id}")
        seen.add(chunk_id)
        text = record.get("text")
        start, end = record.get("start_char"), record.get("end_char")
        if not isinstance(text, str):
            raise SearchCorpusError(f"{label}: текст должен быть строкой.")
        if INVALID_UNICODE.search(text):
            raise SearchCorpusError(f"{label}: текст содержит некорректный символ.")
        if (type(start) is not int or type(end) is not int or start < 0
                or end - start != len(text) or (limit is not None and len(text) > limit)):
            raise SearchCorpusError(f"{label}: неверные границы текста.")
        local_source = read_source(record)
        # Один файл фрагментов относится к одной странице, даже без структуры.
        for key in ("document_id", "page_id"):
            if key in local_source and identities.setdefault(key, local_source[key]) != local_source[key]:
                raise SearchCorpusError(f"{label}: сведения об источнике не совпали ({key}).")
        item = {**source, **local_source}
        for key in ("chunk_id", "block_id", "text", "start_char", "end_char"):
            item[key] = record[key]
        if "line_ids" in record:
            line_ids = record["line_ids"]
            if (not isinstance(line_ids, list)
                    or any(not valid_id(value) for value in line_ids)
                    or len(line_ids) != len(set(line_ids))):
                raise SearchCorpusError(f"{label}: неверные ссылки на строки.")
            item["line_ids"] = line_ids
        item["tokens"] = tokenize(text, tokenizer)
        if not item["tokens"]:
            excluded.append(chunk_id)
        chunks.append(item)
    return SearchCorpus(path, source, tuple(chunks), tuple(excluded), limit, tokenizer, read_page_index(payload))
