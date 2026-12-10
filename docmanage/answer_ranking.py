from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from math import fsum

from .answer_candidates import positive_int
from .bm25_search import finite_number
from .search_corpus import stem_russian_word, tokenize, validate_tokenizer
from .tfidf_search import SearchError, cosine_similarity, vector_norm


WEIGHTS = {"coverage": 0.55, "cosine": 0.25, "retrieval_prior": 0.15, "type_match": 0.05}
MIN_COVERAGE = 0.5
OVERLAP_LIMIT = 0.8
QUESTION_WORDS = frozenset(
    "что такое как зачем почему какой какая какие какого каком когда где кто кем чей сколько "
    "для это ли из в на по и при у о об с со от к чем чём быть бы означает называется дай определение "
    "количество году причине работает выполняется образом сравни отличается отличаются разница "
    "is are a an the what how why when where who which much many does do was were of for in to difference between".split()
)
QUESTION_TYPES = {
    "definition": r"что (?:такое|означает|называется)|дай определение|what is",
    "quantity": r"сколько|какое количество|how (?:many|much)",
    "date": r"когда|в каком году|when",
    "reason": r"почему|по какой причине|why",
    "process": r"как (?:работает|выполняется|рассчитывается)|каким образом|how does",
    "comparison": r"чем (?:отличается|отличаются)|в чем разница|сравни|difference between",
}
TYPE_CUES = {
    "definition": r"\b(?:это|называется|представляет собой|является|определяется как|is defined as)\b",
    "quantity": r"(?<!\w)\d+(?:[.,]\d+)*(?!\w)",
    "date": r"\b(?:1[5-9]\d{2}|20\d{2}|2100)\b|\b(?:0?[1-9]|[12]\d|3[01])[/.-](?:0?[1-9]|1[0-2])[/.-]\d{2,4}\b",
    "reason": r"\b(?:потому что|так как|в связи с|поскольку|because)\b",
    "process": r"\b(?:сначала|затем|после этого|далее|first|then)\b",
    "comparison": r"\b(?:в отличие от|по сравнению с|тогда как|в то время как|whereas|unlike)\b",
}


@dataclass(frozen=True, slots=True)
class Question:
    text: str
    tokenizer: str
    kind: str
    search_tokens: tuple[str, ...]
    informative: tuple[str, ...]


def prepare_question(text: str, tokenizer: str = "basic") -> Question:
    if not isinstance(text, str) or not text.strip():
        raise SearchError("Введите вопрос.")
    validate_tokenizer(tokenizer)
    tokens = tokenize(text)
    if not tokens:
        raise SearchError("В вопросе нет слов или чисел.")
    normalized = " ".join(tokens)
    kind = next((name for name, cue in QUESTION_TYPES.items()
                 if re.search(rf"(?:^| )(?:{cue})(?: |$)", normalized)), "general")
    # Служебные слова отбрасываем до сокращения окончаний, но не удаляем отрицания.
    informative = tuple(token for token in tokens if token not in QUESTION_WORDS)
    if tokenizer == "stem":
        tokens = tuple(map(stem_russian_word, tokens))
        informative = tuple(map(stem_russian_word, informative))
    return Question(text, tokenizer, kind, tokens, informative)


def final_score(features: dict[str, float]) -> float:
    if any(not finite_number(features.get(key)) or not 0 <= features[key] <= 1 for key in WEIGHTS):
        raise SearchError("Признаки ответа должны быть числами от 0 до 1.")
    return fsum(weight * features[name] for name, weight in WEIGHTS.items())


def matches_type(text: str, kind: str) -> float:
    cue = TYPE_CUES.get(kind)
    if cue is None:
        return 0.0
    content = text if kind in ("quantity", "date") else " ".join(tokenize(text))
    return float(bool(re.search(cue, content)))


def rank_candidates(candidates: list[dict], question: Question) -> list[dict]:
    if not question.informative:
        return []
    query = Counter(question.informative)
    norm = vector_norm(query)
    scored = []
    for candidate in candidates:
        rank = candidate.get("retrieval_rank")
        positive_int(rank, "Позиция результата поиска")
        tokens = Counter(tokenize(candidate["text"], question.tokenizer))
        terms = sorted(query.keys() & tokens.keys())
        features = {
            "coverage": len(terms) / len(query),
            "cosine": cosine_similarity(query, tokens, left_norm=norm),
            "retrieval_prior": 1 / rank,
            "type_match": matches_type(candidate["text"], question.kind),
        }
        scored.append({**candidate, **features, "matched_terms": terms, "final_score": final_score(features)})
    return heuristic_order(scored)


def heuristic_order(scored: list[dict]) -> list[dict]:
    return sorted(scored, key=lambda row: (
        -row["final_score"], -row["coverage"], row["retrieval_rank"],
        row["end_char"] - row["start_char"], row["candidate_id"],
    ))


def overlap_length(a: dict, b: dict) -> int:
    if a["block_id"] != b["block_id"]:
        return 0
    return max(0, min(a["end_char"], b["end_char"]) - max(a["start_char"], b["start_char"]))


def select_answers(
    ranked: list[dict], top_answers: int = 3, min_coverage: float = MIN_COVERAGE,
) -> list[dict]:
    positive_int(top_answers, "Число ответов")
    if not finite_number(min_coverage) or not 0 <= min_coverage <= 1:
        raise SearchError("Порог покрытия должен быть числом от 0 до 1.")
    selected = []
    for row in ranked:
        if not row["matched_terms"] or row["coverage"] < min_coverage:
            continue
        length = row["end_char"] - row["start_char"]
        if any((row.get("document_id"), row.get("page_id")) == (prior.get("document_id"), prior.get("page_id"))
               and overlap_length(row, prior) >= OVERLAP_LIMIT * min(length, prior["end_char"] - prior["start_char"])
               for prior in selected):
            continue
        selected.append({**row, "rank": len(selected) + 1})
        if len(selected) == top_answers:
            break
    return selected
