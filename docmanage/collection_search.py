from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .answer_candidates import AnswerSource, save_answer_json
from .bm25_search import Bm25Index
from .document_collection import (
    DocumentCollection, PreparedDocument, PreparedPage, load_collection_manifest, load_document_manifest, load_prepared_page,
)
from .search import build_search_index
from .search_corpus import SearchCorpus, tokenize, valid_id, validate_tokenizer
from .tfidf_search import SearchError, TfidfIndex, validate_top_k


PageKey = tuple[str, str]
ChunkKey = tuple[str, str, str]


@dataclass(frozen=True, slots=True)
class CollectionPage:
    document: PreparedDocument
    page: PreparedPage
    source: AnswerSource

    def fields(self) -> dict:
        return {
            "document_id": self.document.document_id, "document_name": self.document.document_name,
            "page_id": self.page.page_id, "page_number": self.page.page_number, "page_index": self.page.page_index,
            "source_structure": str(self.source.structure_path), "source_chunks": str(self.source.corpus.path),
            "document_identity": "prepared_metadata" if "document_id" in self.source.metadata else "manifest",
        }


@dataclass(frozen=True, slots=True)
class CollectionIndex:
    collection: DocumentCollection
    documents: dict[str, PreparedDocument]
    pages: dict[PageKey, CollectionPage]
    chunks: dict[ChunkKey, dict]
    model: TfidfIndex | Bm25Index
    scope_type: str
    protected_paths: tuple[Path, ...]
    warnings: tuple[str, ...]

    def scope(self) -> dict:
        return {
            "search_scope": self.scope_type, "index_scope": "selected_before_indexing",
            "collection_id": self.collection.collection_id, "source_collection": str(self.collection.path),
            "selected_document_ids": list(self.documents),
            "selected_pages": [{"document_id": doc, "page_id": page} for doc, page in self.pages],
            "selected_document_count": len(self.documents), "selected_page_count": len(self.pages),
            "documents": [{
                "document_id": doc.document_id, "document_name": doc.document_name,
                "prepared_page_count": len(doc.pages), "total_page_count": doc.total_page_count,
                "unprepared_page_count": doc.unprepared_page_count,
                "original_available": doc.source_path.is_file() if doc.source_path else None,
            } for doc in self.documents.values()],
        }

    def search_tokens(self, tokens: tuple[str, ...], query: str, top_k: int) -> dict:
        results = self.model.search_tokens(tokens, top_k)
        scope = self.scope()
        indexed = self.model.indexed_chunk_count
        report = {
            "schema_version": 1, "scope_type": "collection", **scope,
            "algorithm": "bm25" if isinstance(self.model, Bm25Index) else "tfidf_cosine",
            "tokenizer": self.model.tokenizer, "query": query, "query_tokens": list(tokens), "top_k": top_k,
            "corpus_chunk_count": len(self.chunks), "loaded_chunk_count": len(self.chunks),
            "indexed_chunk_count": indexed, "excluded_chunk_count": len(self.chunks) - indexed,
            "result_count": len(results), "results": results, "warnings": list(self.warnings),
        }
        if isinstance(self.model, Bm25Index):
            report["parameters"] = {"k1": self.model.k1, "b": self.model.b}
        return report

    def search(self, query: str, top_k: int = 5) -> dict:
        validate_top_k(top_k)
        if not query.strip():
            raise SearchError("Введите поисковый запрос.")
        tokens = tokenize(query, self.model.tokenizer)
        if not tokens:
            raise SearchError("В запросе нет слов или чисел.")
        return self.search_tokens(tokens, query, top_k)


def build_collection_index(
    collection: str | Path | DocumentCollection, *, document_ids: list[str] | None = None,
    page_keys: list[PageKey] | None = None, algorithm: str = "tfidf", tokenizer: str = "basic",
    k1: float | None = None, b: float | None = None,
) -> CollectionIndex:
    validate_tokenizer(tokenizer)
    if not isinstance(collection, DocumentCollection):
        collection = load_collection_manifest(collection)
    if any(not valid_id(value) for value in (document_ids or ())):
        raise SearchError("В фильтре документов нужен непустой ID.")
    if any(not isinstance(key, (tuple, list)) or len(key) != 2 or not all(valid_id(value) for value in key)
           for key in (page_keys or ())):
        raise SearchError("Для страницы нужны ID документа и страницы.")
    ids, selected_pages = set(document_ids or ()), set(map(tuple, page_keys or ()))
    if (document_ids and len(ids) != len(document_ids)) or (page_keys and len(selected_pages) != len(page_keys)):
        raise SearchError("Документы или страницы в фильтре повторяются.")
    page_documents = {doc_id for doc_id, _ in selected_pages}
    unknown = (ids | page_documents) - collection.manifests.keys()
    if unknown:
        raise SearchError(f"Документ не найден в коллекции: {', '.join(sorted(unknown))}.")
    if ids and not page_documents <= ids:
        raise SearchError("Выбранная страница не входит в список документов.")
    chosen = page_documents or ids or set(collection.manifests)
    documents, pages, chunks, warnings = {}, {}, {}, []
    seen_content, seen_originals = {}, {}
    protected = {collection.path, *collection.manifests.values()}
    for doc_id, manifest in collection.manifests.items():
        if doc_id not in chosen:
            continue
        doc = load_document_manifest(manifest)
        if doc.document_id != doc_id:
            raise SearchError(f"Манифест {manifest} относится не к документу {doc_id}.")
        known_pages = {(doc_id, page.page_id) for page in doc.pages}
        unknown_pages = {key[1] for key in selected_pages - known_pages if key[0] == doc_id}
        if unknown_pages:
            raise SearchError(f"Неизвестная страница документа {doc_id}: {', '.join(sorted(unknown_pages))}.")
        documents[doc_id] = doc
        if doc.source_path is not None:
            protected.add(doc.source_path)
        if doc.source_sha256:
            first = seen_originals.setdefault(doc.source_sha256, doc_id)
            if first != doc_id:
                warnings.append(f"Документы {first} и {doc_id} имеют одинаковый хеш оригинала.")
        for page in doc.pages:
            key = (doc_id, page.page_id)
            if selected_pages and key not in selected_pages:
                continue
            source = load_prepared_page(doc, page, tokenizer)
            entry = CollectionPage(doc, page, source)
            pages[key] = entry
            protected.update(source.protected_paths)
            # Совпадение текста не объединяет две независимо указанные страницы.
            if source.blocks:
                content = sha256("\n".join(block["text"] for block in source.blocks.values()).encode()).digest()
                first = seen_content.setdefault(content, key)
                if first != key:
                    warnings.append(f"Страницы {first!r} и {key!r} содержат одинаковый подготовленный текст.")
            for record in source.corpus.chunks:
                chunk_key = (*key, record["chunk_id"])
                chunks[chunk_key] = {**record, **entry.fields(), "chunk_key": list(chunk_key)}
    # Один набор строк в порядке манифеста: прежние ядра считают общие N, DF и avgdl.
    indexed_corpus = SearchCorpus(collection.path, {}, tuple(chunks.values()), (), None, tokenizer)
    model = build_search_index(indexed_corpus, algorithm, k1, b)
    scope = "pages" if selected_pages else "documents" if ids else "collection"
    return CollectionIndex(collection, documents, pages, chunks, model, scope, tuple(sorted(protected)), tuple(warnings))


def search_collection(
    collection: str | Path, query: str, top_k: int = 5, output: str | Path | None = None, **options,
) -> dict:
    index = build_collection_index(collection, **options)
    report = index.search(query, top_k)
    if output is not None:
        save_answer_json(report, output, index.protected_paths)
    return report
