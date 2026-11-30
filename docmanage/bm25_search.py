from __future__ import annotations

from collections import Counter
from copy import deepcopy
from math import fsum, isfinite, log1p
from typing import Sequence

from .search_corpus import SearchCorpus, tokenize
from .tfidf_search import SearchError, document_frequency, rank_matches, validate_top_k


DEFAULT_K1 = 1.5
DEFAULT_B = 0.75


def finite_number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def bm25_idf(frequencies: dict[str, int], count: int) -> dict[str, float]:
    if count < 0 or any(not 1 <= frequency <= count for frequency in frequencies.values()):
        raise SearchError("Частоты терминов не совпали с размером корпуса.")
    return {
        term: log1p((count - frequency + 0.5) / (frequency + 0.5))
        for term, frequency in frequencies.items()
    }


class Bm25Index:
    def __init__(self, corpus: SearchCorpus, k1: float = DEFAULT_K1, b: float = DEFAULT_B) -> None:
        if not finite_number(k1) or k1 < 0:
            raise SearchError("k1 должен быть конечным числом не меньше нуля.")
        if not finite_number(b) or not 0 <= b <= 1:
            raise SearchError("b должен быть числом от 0 до 1.")
        self.k1 = float(k1)
        self.b = float(b)
        self.tokenizer = corpus.tokenizer
        chunks = [chunk for chunk in corpus.chunks if chunk["tokens"]]
        self.indexed_chunk_count = len(chunks)
        self.average_length = sum(len(chunk["tokens"]) for chunk in chunks) / len(chunks) if chunks else 0.0
        self.idf = bm25_idf(document_frequency([chunk["tokens"] for chunk in chunks]), len(chunks))
        self._entries = []
        self._frequency_scale = 1 / (self.k1 + 1)
        length_scale = self.k1 / (self.k1 + 1)
        for chunk in chunks:
            tokens = chunk["tokens"]
            # Делим числитель и знаменатель на k1 + 1, чтобы избежать переполнения.
            length_penalty = length_scale * (1 - self.b + self.b * len(tokens) / self.average_length)
            source = {key: deepcopy(value) for key, value in chunk.items() if key != "tokens"}
            self._entries.append((source, Counter(tokens), length_penalty))

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        return self.search_tokens(tokenize(query, self.tokenizer), top_k)

    def search_tokens(self, tokens: Sequence[str], top_k: int = 5) -> list[dict]:
        validate_top_k(top_k)
        # Повторы в запросе не меняют оценку, а новые слова не меняют словарь.
        terms = {term: self.idf[term] for term in tokens if term in self.idf}
        if not terms:
            return []
        matches = []
        for source, counts, length_penalty in self._entries:
            score = fsum(
                idf * (counts[term] / (counts[term] * self._frequency_scale + length_penalty))
                for term, idf in terms.items() if term in counts
            )
            if score > 0:
                matches.append((score, source))
        return rank_matches(matches, top_k)
