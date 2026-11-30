import json
from pathlib import Path

import pytest

from docmanage.search_corpus import load_search_corpus
from docmanage.search_evaluation import summarize_rankings
from docmanage.tfidf_search import TfidfIndex


FIXTURES = Path(__file__).with_name("search_fixtures")


def evaluate_rankings(cases, top_k):
    metrics = summarize_rankings(cases, top_k)
    return {
        "labeled_query_count": metrics["positive_count"],
        "hit_rate": metrics["hit_rate"],
        "mrr": metrics["mrr"],
        "no_match_count": metrics["negative_count"],
        "correct_no_match_count": metrics["empty_count"],
    }


def test_metrics_use_first_relevant_position_and_ignore_past_k():
    cases = [(["a", "b"], ["b", "a"]), (["c"], ["x", "c"]), (["d"], ["x", "y", "d"]), ([], ["x"])]
    assert evaluate_rankings(cases, 2) == pytest.approx({
        "labeled_query_count": 3, "hit_rate": 2 / 3, "mrr": 0.5,
        "no_match_count": 1, "correct_no_match_count": 0,
    })


def test_metrics_handle_empty_queries_and_results():
    for cases in [[], [([], [])]]:
        metrics = evaluate_rankings(cases, 3)
        assert metrics["hit_rate"] is metrics["mrr"] is None
        assert metrics["no_match_count"] == metrics["correct_no_match_count"] == len(cases)
    metrics = evaluate_rankings([(["known"], [])], 3)
    assert metrics["hit_rate"] == metrics["mrr"] == 0


@pytest.mark.parametrize("cases", [[(["a"], ["a", "a"])], [(["a", "a"], [])], [("a", [])], [([1], [])]])
def test_metrics_reject_duplicate_ids_or_bad_labels(cases):
    with pytest.raises(ValueError, match="уникальных"):
        evaluate_rankings(cases, 3)


def run_fixture_evaluation():
    corpus = load_search_corpus(FIXTURES / "page_chunks.json")
    index = TfidfIndex(corpus)
    data = json.loads((FIXTURES / "queries.json").read_text(encoding="utf-8"))
    top_k = data["top_k"]
    ids = {chunk["chunk_id"] for chunk in corpus.chunks}
    cases = []
    for case in data["queries"]:
        assert set(case["relevant"]) <= ids
        retrieved = [item["chunk_id"] for item in index.search(case["query"], top_k)]
        cases.append((case["relevant"], retrieved))
    return {"indexed_chunk_count": index.indexed_chunk_count, "top_k": top_k, **evaluate_rankings(cases, top_k)}


def test_retrieval_on_labeled_educational_texts():
    metrics = run_fixture_evaluation()
    assert metrics["indexed_chunk_count"] == 10
    assert metrics["labeled_query_count"] == 8
    assert metrics["correct_no_match_count"] == metrics["no_match_count"] == 1
    assert metrics["hit_rate"] == 1.0
    assert metrics["mrr"] >= 0.8
