from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from re import fullmatch

from .answer_candidates import AnswerSource, load_answer_source, read_answer_json, save_answer_json
from .documents import DocumentRegistrationError, calculate_sha256, load_manifest
from .page_structure import PageStructureError, check_bbox
from .search import resolve_reference
from .search_corpus import SearchCorpusError, valid_id
from .tfidf_search import SearchError


@dataclass(frozen=True, slots=True)
class PreparedPage:
    page_id: str
    page_index: int | None
    page_number: int | None
    structure_path: Path
    chunks_path: Path
    structure_sha256: str | None
    chunks_sha256: str | None


@dataclass(frozen=True, slots=True)
class PreparedDocument:
    path: Path
    document_id: str
    document_name: str
    source_type: str
    source_path: Path | None
    source_sha256: str | None
    total_page_count: int | None
    pages: tuple[PreparedPage, ...]

    @property
    def unprepared_page_count(self) -> int | None:
        return None if self.total_page_count is None else self.total_page_count - len(self.pages)


@dataclass(frozen=True, slots=True)
class DocumentCollection:
    path: Path
    collection_id: str
    collection_name: str
    manifests: dict[str, Path]


def input_path(value: str | Path) -> Path:
    return resolve_reference(Path.cwd() / "_", str(value))


def text_field(record: dict, key: str) -> str:
    if not valid_id(record.get(key)):
        raise SearchError(f"В манифесте нужно поле {key}.")
    return record[key]


def list_field(record: dict, key: str) -> list:
    if not isinstance(record.get(key), list):
        raise SearchError(f"В манифесте нужен список {key}.")
    if any(not isinstance(item, dict) for item in record[key]):
        raise SearchError(f"Неверная запись в списке {key}.")
    return record[key]


def optional_hash(record: dict, key: str) -> str | None:
    value = record.get(key)
    if value is not None and (not isinstance(value, str) or not fullmatch(r"[a-f0-9]{64}", value)):
        raise SearchError(f"Неверный хеш {key}.")
    return value


def file_hash(path: Path) -> str:
    try:
        if not path.is_file():
            raise SearchError(f"Нужен файл: {path}")
        return calculate_sha256(path)
    except (OSError, DocumentRegistrationError) as error:
        raise SearchError(f"Не удалось прочитать файл: {path}") from error


def optional_number(record: dict, key: str, minimum: int = 0) -> int | None:
    value = record.get(key)
    if value is not None and (type(value) is not int or value < minimum):
        raise SearchError(f"Неверное число {key}.")
    return value


def verify_schema(record: dict, label: str, count: int) -> None:
    if type(record.get("schema_version")) is not int or record["schema_version"] != 1:
        raise SearchError("Версия манифеста не поддерживается.")
    if type(record.get(label)) is not int or record[label] != count:
        raise SearchError(f"Счётчик {label} не совпал со списком.")


def document_from_payload(record: dict, path: Path, *, check_counts: bool = True) -> PreparedDocument:
    entries = list_field(record, "pages")
    if check_counts:
        verify_schema(record, "prepared_page_count", len(entries))
    count = optional_number(record, "total_page_count")
    if count is not None and len(entries) > count:
        raise SearchError("Подготовленных страниц больше, чем страниц в документе.")
    if check_counts and "unprepared_page_count" in record and (
        optional_number(record, "unprepared_page_count") != (None if count is None else count - len(entries))
    ):
        raise SearchError("Счётчик неподготовленных страниц не совпал с данными.")
    pages, ids, positions = [], set(), set()
    for row in entries:
        page_id = text_field(row, "page_id")
        index, number = optional_number(row, "page_index"), optional_number(row, "page_number", 1)
        if index is not None and number is not None and index + 1 != number:
            raise SearchError(f"Номер не совпал с индексом страницы: {page_id}.")
        if index is None and number is not None:
            index = number - 1
        if index is not None:
            number = index + 1
        if page_id in ids or (number is not None and number in positions):
            raise SearchError(f"Дублируется страница: {page_id}.")
        if number is not None:
            if count is not None and number > count:
                raise SearchError(f"Страница {page_id} выходит за границы документа.")
            positions.add(number)
        ids.add(page_id)
        pages.append(PreparedPage(
            page_id, index, number, resolve_reference(path, text_field(row, "structure_path")),
            resolve_reference(path, text_field(row, "chunks_path")),
            optional_hash(row, "structure_sha256"), optional_hash(row, "chunks_sha256"),
        ))
    original = resolve_reference(path, text_field(record, "source_path")) if record.get("source_path") is not None else None
    return PreparedDocument(path, text_field(record, "document_id"), text_field(record, "document_name"),
                            text_field(record, "source_type"), original, optional_hash(record, "source_sha256"),
                            count, tuple(pages))


def load_document_manifest(path: str | Path) -> PreparedDocument:
    manifest = input_path(path)
    return document_from_payload(read_answer_json(manifest), manifest)


def load_collection_manifest(path: str | Path) -> DocumentCollection:
    manifest = input_path(path)
    record = read_answer_json(manifest)
    entries = list_field(record, "documents")
    verify_schema(record, "document_count", len(entries))
    manifests = {}
    for row in entries:
        document_id = text_field(row, "document_id")
        if document_id in manifests:
            raise SearchError(f"Дублируется документ: {document_id}.")
        manifests[document_id] = resolve_reference(manifest, text_field(row, "manifest_path"))
    return DocumentCollection(manifest, text_field(record, "collection_id"), text_field(record, "collection_name"), manifests)


def load_prepared_page(
    document: PreparedDocument, page: PreparedPage, tokenizer: str = "basic", *, preparing: bool = False,
) -> AnswerSource:
    try:
        for path, expected in ((page.structure_path, page.structure_sha256), (page.chunks_path, page.chunks_sha256)):
            if expected is not None and file_hash(path) != expected:
                raise SearchError(f"Изменился файл {path}. Соберите манифест заново.")
        source = load_answer_source(page.chunks_path, page.structure_path, tokenizer)
        for key, value in (("document_id", document.document_id), ("page_id", page.page_id)):
            if key in source.metadata and source.metadata[key] != value:
                raise SearchError(f"Поле {key} не совпало со страницей манифеста.")
        if source.page_index is not None and source.page_index != page.page_index and (
            page.page_index is not None or not preparing
        ):
            raise SearchError("Номер страницы не совпал с подготовленными данными. Соберите манифест заново.")
        for block in source.blocks.values():
            if "bbox" in block:
                check_bbox(block["bbox"])
                left, top, right, bottom = block["bbox"]
                for line in block["lines"]:
                    if "bbox" in line:
                        x0, y0, x1, y1 = line["bbox"]
                        if not (left <= x0 < x1 <= right and top <= y0 < y1 <= bottom):
                            raise SearchError(f"Координаты строки {line['line_id']} выходят за границы блока.")
        if document.source_type == "image" and document.source_path is not None and (
            "source_image" in source.metadata and Path(source.metadata["source_image"]) != document.source_path
        ):
            raise SearchError("Страница ссылается на другое исходное изображение.")
        return source
    except (SearchError, SearchCorpusError, PageStructureError) as error:
        raise SearchError(f"Документ {document.document_id}, страница {page.page_id} "
                          f"({page.structure_path}, {page.chunks_path}): {error}") from error


def manifest_link(output: Path, target: Path) -> str:
    # Относительный путь сохраняется при переносе общего дерева артефактов.
    return os.path.relpath(target, output.parent)


def prepare_document(spec: str | Path, output: str | Path, *, registry: Path | None = None) -> dict:
    path = input_path(spec)
    destination = input_path(output)
    record = read_answer_json(path)
    document_id = text_field(record, "document_id")
    if registry is not None:
        try:
            registered = next((entry for entry in load_manifest(registry) if entry.document_id == document_id), None)
        except DocumentRegistrationError as error:
            raise SearchError(f"Не удалось прочитать реестр документов: {error}") from error
        if registered is not None:
            expected = {"document_name": registered.original_name, "source_type": registered.document_kind,
                        "source_path": registered.absolute_path, "source_sha256": registered.sha256}
            for key, value in expected.items():
                supplied = record.get(key)
                if key == "source_path" and valid_id(supplied):
                    supplied = str(resolve_reference(path, supplied))
                if supplied is not None and supplied != value:
                    raise SearchError(f"Поле {key} не совпало с реестром документов.")
                record[key] = value
    document = document_from_payload(record, path, check_counts=False)
    protected = [path]
    pages, positions = [], set()
    for page in document.pages:
        source = load_prepared_page(document, page, preparing=True)
        protected.extend(source.protected_paths)
        index = page.page_index if page.page_index is not None else source.page_index
        number = index + 1 if index is not None else None
        if number is not None:
            if number in positions or (document.total_page_count is not None and number > document.total_page_count):
                raise SearchError(f"Повторный или недопустимый номер исходной страницы: {number}.")
            positions.add(number)
        pages.append({
            "page_id": page.page_id, "page_index": index, "page_number": number,
            "structure_path": manifest_link(destination, page.structure_path), "chunks_path": manifest_link(destination, page.chunks_path),
            "structure_sha256": file_hash(page.structure_path), "chunks_sha256": file_hash(page.chunks_path),
        })
    original_hash = document.source_sha256
    if document.source_path is not None:
        protected.append(document.source_path)
        if document.source_path.exists():
            actual_hash = file_hash(document.source_path)
            if original_hash is not None and original_hash != actual_hash:
                raise SearchError(f"Изменился исходный документ: {document.source_path}")
            original_hash = actual_hash
    if registry is not None:
        protected.append(registry.resolve())
    report = {
        "schema_version": 1, "document_id": document_id, "document_name": document.document_name,
        "source_type": document.source_type, "source_sha256": original_hash,
        "source_path": manifest_link(destination, document.source_path) if document.source_path is not None else None,
        "total_page_count": document.total_page_count, "prepared_page_count": len(pages),
        "unprepared_page_count": document.unprepared_page_count, "pages": pages,
    }
    save_answer_json(report, output, tuple(protected))
    return report


def prepare_collection(
    manifests: list[str] | list[Path], output: str | Path, *, collection_id: str, collection_name: str,
) -> dict:
    text_field({"collection_id": collection_id}, "collection_id")
    text_field({"collection_name": collection_name}, "collection_name")
    destination = input_path(output)
    entries, seen, protected = [], set(), []
    for path in manifests:
        document = load_document_manifest(path)
        if document.document_id in seen:
            raise SearchError(f"Дублируется документ: {document.document_id}.")
        seen.add(document.document_id)
        for page in document.pages:
            protected.extend(load_prepared_page(document, page).protected_paths)
        protected.append(document.path)
        if document.source_path is not None:
            protected.append(document.source_path)
        entries.append({"document_id": document.document_id, "manifest_path": manifest_link(destination, document.path)})
    report = {"schema_version": 1, "collection_id": collection_id, "collection_name": collection_name,
              "document_count": len(entries), "documents": entries}
    save_answer_json(report, output, tuple(protected))
    return report
