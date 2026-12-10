from __future__ import annotations

from .answer_candidates import MAX_CANDIDATE_CHARS
from .answer_ranking import QUESTION_WORDS, Question, matches_type, rank_candidates
from .bm25_search import finite_number
from .search_corpus import tokenize
from .tfidf_search import SearchError


FEATURE_SCHEMA_VERSION = 1
FEATURE_NAMES = (
    "query_coverage", "token_cosine", "retrieval_prior", "question_type_match",
    "candidate_term_precision", "exact_phrase_match", "longest_query_run", "candidate_length_ratio",
    "query_length_ratio", "numeric_match", "definition_marker", "sentence_count_ratio",
)


def feature_schema() -> dict:
    return {"feature_schema_version": FEATURE_SCHEMA_VERSION, "feature_names": list(FEATURE_NAMES),
            "feature_count": len(FEATURE_NAMES)}


def check_features(values: object) -> None:
    if not isinstance(values, list) or len(values) != len(FEATURE_NAMES) or any(
        not finite_number(v) or not 0 <= v <= 1 for v in values
    ):
        raise SearchError("Неверный вектор признаков ранжировщика.")


def longest_run(query: tuple[str, ...], candidate: tuple[str, ...]) -> int:
    previous = [0] * (len(query) + 1)
    best = 0
    for token in candidate:
        # При несовпадении цепочка обнуляется, пропускать слова нельзя.
        current = [0] + [previous[i] + 1 if term == token else 0 for i, term in enumerate(query)]
        best = max(best, max(current))
        previous = current
    return best


def candidate_vectors(
    candidates: list[dict], question: Question, max_chars: int = MAX_CANDIDATE_CHARS,
) -> list[dict]:
    ranked = {item["candidate_id"]: item for item in rank_candidates(candidates, question)}
    if not question.informative:
        if candidates:
            raise SearchError("Вопрос без информативных слов не должен иметь кандидатов.")
        return []
    basic = tokenize(question.text)
    phrase = tuple(token for token in basic if token not in QUESTION_WORDS)
    query_numbers = {token for token in basic if token.isdecimal()}
    q = question.informative
    result = []
    for raw in candidates:
        item = ranked[raw["candidate_id"]]
        text = item["text"]
        if type(max_chars) is not int or not 0 < len(text) <= max_chars:
            raise SearchError("Длина кандидата выходит за пределы схемы признаков.")
        candidate_basic = tokenize(text)
        candidate_tokens = candidate_basic if question.tokenizer == "basic" else tokenize(text, question.tokenizer)
        unique = set(candidate_tokens)
        numbers = {token for token in candidate_basic if token.isdecimal()}
        exact = len(phrase) > 1 and any(
            candidate_basic[i:i + len(phrase)] == phrase for i in range(len(candidate_basic) - len(phrase) + 1)
        )
        values = [
            item["coverage"], item["cosine"], item["retrieval_prior"], item["type_match"],
            len(set(q) & unique) / len(unique) if unique else 0.0, float(exact),
            longest_run(q, candidate_tokens) / len(q), len(text) / max_chars,
            min(len(q) / 32, 1.0), len(query_numbers & numbers) / len(query_numbers) if query_numbers else 0.0,
            matches_type(text, "definition"), 1.0 if item["candidate_type"] == "sentence_pair" else 0.5,
        ]
        check_features(values)
        result.append({**item, "features": values})
    return result
