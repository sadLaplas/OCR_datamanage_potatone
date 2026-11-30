from __future__ import annotations

from collections import Counter
from copy import deepcopy
from math import fsum, log, sqrt
from typing import Sequence

from .search_corpus import SearchCorpus, tokenize


class SearchError(ValueError):
    pass


def term_frequency(tokens: Sequence[str]) -> dict[str, float]:
    return {term: count / len(tokens) for term, count in Counter(tokens).items()}


def document_frequency(documents: Sequence[Sequence[str]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for tokens in documents:
        # Каждый фрагмент учитывается один раз для каждого своего термина.
        counts.update(dict.fromkeys(tokens, 1))
    return dict(counts)


def inverse_document_frequency(frequencies: dict[str, int], count: int) -> dict[str, float]:
    if count < 0 or any(not 1 <= frequency <= count for frequency in frequencies.values()):
        raise SearchError("Частоты терминов не совпали с размером корпуса.")
    # Сглаживание оставляет вес 1 даже у термина из всех фрагментов.
    return {term: log((count + 1) / (frequency + 1)) + 1 for term, frequency in frequencies.items()}


def tfidf_vector(tokens: Sequence[str], idf: dict[str, float]) -> dict[str, float]:
    return {term: tf * idf[term] for term, tf in term_frequency(tokens).items() if term in idf}


def vector_norm(vector: dict[str, float]) -> float:
    return sqrt(fsum(weight * weight for weight in vector.values()))


def dot_product(left: dict[str, float], right: dict[str, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return fsum(weight * right[term] for term, weight in left.items() if term in right)


def cosine_similarity(
    left: dict[str, float],
    right: dict[str, float],
    left_norm: float | None = None,
    right_norm: float | None = None,
) -> float:
    left_norm = vector_norm(left) if left_norm is None else left_norm
    right_norm = vector_norm(right) if right_norm is None else right_norm
    # Нет общих весов у запроса без известных слов или у пустого фрагмента.
    if not left_norm or not right_norm:
        return 0.0
    return min(1.0, dot_product(left, right) / (left_norm * right_norm))


def validate_top_k(top_k: int) -> None:
    if type(top_k) is not int or top_k <= 0:
        raise SearchError("Число результатов должно быть целым и больше нуля.")


def rank_matches(matches: list[tuple[float, dict]], top_k: int) -> list[dict]:
    # Стабильная сортировка оставляет порядок корпуса при равных оценках.
    matches.sort(key=lambda match: match[0], reverse=True)
    return [
        {**deepcopy(source), "rank": rank, "score": score}
        for rank, (score, source) in enumerate(matches[:top_k], start=1)
    ]


class TfidfIndex:
    def __init__(self, corpus: SearchCorpus) -> None:
        self.tokenizer = corpus.tokenizer
        chunks = [chunk for chunk in corpus.chunks if chunk["tokens"]]
        self.indexed_chunk_count = len(chunks)
        frequencies = document_frequency([chunk["tokens"] for chunk in chunks])
        self.idf = inverse_document_frequency(frequencies, self.indexed_chunk_count)
        self._entries = []
        for chunk in chunks:
            vector = tfidf_vector(chunk["tokens"], self.idf)
            source = {key: deepcopy(value) for key, value in chunk.items() if key != "tokens"}
            self._entries.append((source, vector, vector_norm(vector)))

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        return self.search_tokens(tokenize(query, self.tokenizer), top_k)

    def search_tokens(self, tokens: Sequence[str], top_k: int = 5) -> list[dict]:
        validate_top_k(top_k)
        query_vector = tfidf_vector(tokens, self.idf)
        if not query_vector:
            return []
        norm = vector_norm(query_vector)
        matches = []
        for source, vector, chunk_norm in self._entries:
            score = cosine_similarity(query_vector, vector, norm, chunk_norm)
            if score > 0:
                matches.append((score, source))
        return rank_matches(matches, top_k)
