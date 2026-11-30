import json
from pathlib import Path

import pytest

from docmanage.cli import main
from docmanage.search_evaluation import evaluate_search, load_annotations, summarize_rankings
from docmanage.tfidf_search import SearchError


FIXTURES = Path(__file__).with_name("search_comparison_fixtures")


@pytest.mark.parametrize("k,precision,recall", [(3, 1 / 3, 0.5), (4, 0.5, 1.0), (5, 0.4, 1.0)])
def test_metrics_use_fixed_denominator_and_cutoff(k, precision, recall):
    metrics = summarize_rankings([(["a", "c"], ["b", "a", "d", "c"])], k)
    assert [metrics[key] for key in ("hit_rate", "mrr", "precision", "recall")] == pytest.approx(
        [1, 0.5, precision, recall],
    )


def test_metrics_count_only_positive_queries_and_separate_negatives():
    cases = [(["a"], ["a"]), (["a"], ["b", "a"]), (["a"], []), ([], ["a"]), ([], [])]
    metrics = summarize_rankings(cases, 1)
    assert [metrics[key] for key in ("hit_rate", "mrr", "precision", "recall")] == pytest.approx([1 / 3] * 4)
    assert metrics["positive_count"] == 3 and metrics["negative_count"] == 2
    assert metrics["empty_count"] == metrics["false_match_count"] == 1
    assert metrics["empty_result_rate"] == 0.5


def test_metrics_return_none_when_undefined():
    assert summarize_rankings([], 3)["empty_result_rate"] is None
    negatives = summarize_rankings([([], [])], 5)
    assert all(negatives[name] is None for name in ("hit_rate", "mrr", "precision", "recall"))
    assert negatives["empty_result_rate"] == 1.0


@pytest.mark.parametrize("cases,k", [([], 0), ([], True), ([(["a"], ["a", "a"])], 1), ([(["a", "a"], [])], 1)])
def test_metrics_reject_invalid_cutoff_or_duplicates(cases, k):
    with pytest.raises(SearchError):
        summarize_rankings(cases, k)


@pytest.fixture
def annotation_records():
    return [
        {"query_id": "q1", "query": "описание", "category": "exact", "split": "dev", "relevant_chunk_ids": ["a"]},
        {"query_id": "q2", "query": "правила", "category": "exact", "split": "test", "relevant_chunk_ids": ["b"]},
    ]


@pytest.mark.parametrize("bad", [
    {"query_id": "q1"}, {"relevant_chunk_ids": ["absent"]}, {"relevant_chunk_ids": ["a", "a"]},
    {"relevant_chunk_ids": "b"}, {"query": "   "}, {"query": "?!"},
    {"split": "unknown"}, {"split": "dev"}, {"category": "no_match"},
])
def test_rejects_invalid_annotation_fields(tmp_path, annotation_records, bad):
    annotation_records[1].update(bad)
    path = tmp_path / "queries.json"
    path.write_text(json.dumps({"dataset": "demo", "queries": annotation_records}), encoding="utf-8")
    with pytest.raises(SearchError):
        load_annotations(path, {"a", "b"})


def test_reads_valid_annotations(tmp_path, annotation_records):
    path = tmp_path / "queries.json"
    path.write_text(json.dumps({"dataset": "demo", "queries": annotation_records}), encoding="utf-8")
    assert load_annotations(path, {"a", "b"}) == ("demo", annotation_records)


@pytest.mark.parametrize("content", [None, "{", '{"dataset":"demo","queries":[]}'])
def test_rejects_missing_or_broken_annotations(tmp_path, content):
    path = tmp_path / "queries.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    with pytest.raises(SearchError, match="разметк"):
        load_annotations(path, {"a"})


def test_evaluation_is_deterministic_and_saves_real_report(tmp_path, capsys):
    chunks, queries = FIXTURES / "page_chunks.json", FIXTURES / "queries.json"
    originals = [path.read_bytes() for path in (chunks, queries)]
    output = tmp_path / "отчёты" / "search_comparison.json"
    args = ["evaluate-search", "--chunks", str(chunks), "--queries", str(queries), "--output", str(output)]
    assert main(args) == 0
    assert "Проверено запросов: 37" in capsys.readouterr().out
    report = json.loads(output.read_bytes())
    assert json.dumps(report, allow_nan=False)
    assert evaluate_search(chunks, queries) == report
    assert report["corpus_chunk_count"] == 36
    assert report["query_count"] == report["positive_count"] + report["negative_count"] == 37
    dev, test = (report["query_ids_by_split"][key] for key in ("dev", "test"))
    assert (len(dev), len(test)) == (24, 13)
    assert set(dev).isdisjoint(test)
    assert report["k_values"] == [1, 3, 5]
    assert [(row["algorithm"], row["tokenizer"]) for row in report["configurations"]] == [
        ("tfidf", "basic"), ("tfidf", "stem"), ("bm25", "basic"), ("bm25", "stem"),
    ]
    for config in report["configurations"]:
        result = config["splits"]["test"]
        assert [row["query_id"] for row in result["query_results"]] == test
        assert result["metrics"]["5"]["positive_count"] == 11
        assert result["metrics"]["5"]["negative_count"] == 2
        assert result["metrics"]["5"]["precision"] > 0
        assert result["missed_query_ids_at_5"]
    assert main(args) == 1
    assert main([*args[:-1], str(queries)]) == 1
    assert [path.read_bytes() for path in (chunks, queries)] == originals
