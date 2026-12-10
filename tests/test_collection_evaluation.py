import json

import pytest

from docmanage.cli import main
from docmanage.collection_evaluation import evaluate_collection, qa_metrics, scope_counts, search_metrics
from docmanage.collection_qa import answer_collection
from docmanage.collection_search import build_collection_index
from docmanage.ranker_evaluation import evaluate_answer_ranker
from docmanage.tfidf_search import SearchError
from tests.collection_fixture import build_fixture
from tests.test_ranker_inference import trained


@pytest.fixture(scope="module")
def benchmark(tmp_path_factory):
    return build_fixture(tmp_path_factory.mktemp("collection_fixture"))


def hit(doc, page="page_001", chunk="chunk_0001"):
    return {"document_id": doc, "page_id": page, "chunk_id": chunk}


def span(doc, left=10, right=30, page="page_001"):
    return {**hit(doc, page), "block_id": "block_0001", "start_char": left, "end_char": right}


def test_search_metrics_do_not_match_local_ids_across_sources():
    gold = {"relevant_chunks": [("doc_b", "page_001", "chunk_0001")]}
    wrong = search_metrics([(gold, [hit("doc_a")])])
    assert [wrong[key] for key in ("hit_at_5", "document_hit_at_5", "page_hit_at_5")] == [0] * 3
    right = search_metrics([(gold, [hit("doc_a"), hit("doc_b")])])
    assert right["hit_at_1"] == 0 and right["mrr_at_5"] == 0.5
    assert right["precision_at_5"] == pytest.approx(0.2) and right["recall_at_5"] == 1
    assert search_metrics([(gold, [hit("doc_a", chunk=str(i)) for i in range(6)] + [hit("doc_b")])])["page_hit_at_5"] == 0


def test_span_metrics_check_source_before_coordinates():
    gold = {"gold_answers": [span("doc_b")]}
    right = qa_metrics([(gold, [span("doc_b", 0, 40)])])
    assert right["hit_at_1"] == right["source_hit_at_1"] == 1
    assert right["exact_span_match"] == 0 and right["span_f1"] == pytest.approx(2 / 3)
    wrong = qa_metrics([(gold, [span("doc_a")])])
    assert wrong["source_hit_at_1"] == wrong["span_f1"] == wrong["hit_at_3"] == 0
    assert qa_metrics([(gold, [])])["answerable_abstention_rate"] == 1
    assert qa_metrics([({"gold_answers": []}, [])])["no_answer_accuracy"] == 1
    assert qa_metrics([])["output_coverage"] is None


def test_citation_integrity_and_scope_metrics_have_real_denominators(benchmark):
    path, _ = benchmark
    question = "Сколько слоёв содержит модель Вихрь?"
    a = build_collection_index(path, document_ids=["v1"])
    refs = answer_collection(path, question)["answers"]
    allowed = [row for row in refs if row["document_id"] == "v1"]
    assert scope_counts([(a, [])], citations=True)["citation_integrity"] is None
    counts = scope_counts([(a, refs)], citations=True)
    assert counts["citation_count"] == 2 and counts["scope_violation_rate"] == pytest.approx(0.5)
    assert counts["outside_count"] == counts["queries_with_scope_violation"] == 1
    assert scope_counts([(a, allowed)], citations=True)["citation_integrity"] == 1
    tampered = {**allowed[0], "citation": {**allowed[0]["citation"], "end_char": 999}}
    assert scope_counts([(a, [tampered])], citations=True)["bad_citations"] == 1


@pytest.mark.parametrize("damage", ["bad_range", "scope_flag", "unknown_chunk", "repeated_question", "altered_text"])
def test_broken_annotation_cannot_enter_evaluation(tmp_path, benchmark, damage):
    collection, annotations = benchmark
    raw = json.loads(annotations.read_bytes())
    row = raw["examples"][0]
    if damage == "bad_range":
        row["gold_answers"][0]["end_char"] = 100_000
    elif damage == "scope_flag":
        row["answerable_in_scope"] = False
    elif damage == "unknown_chunk":
        row["relevant_chunks"][0][-1] = "unknown"
    elif damage == "repeated_question":
        raw["examples"][1]["question_id"] = row["question_id"]
    else:
        row["gold_answers"][0]["text"] = "подмена"
    annotated = tmp_path / "bad.json"
    annotated.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(SearchError):
        evaluate_collection(collection, annotated, tmp_path / "out.json")


def test_cli_evaluates_real_collection_without_touching_inputs(benchmark, tmp_path, capsys):
    path, annotations = benchmark
    before = {file: file.read_bytes() for file in path.parent.rglob("*.json")}
    first, repeat = tmp_path / "report.json", tmp_path / "repeat.json"
    args = ["evaluate-collection", "--collection", str(path), "--annotations", str(annotations), "--output"]
    assert main([*args, str(first)]) == 0
    assert "ошибок цитирования 0, вне области 0" in capsys.readouterr().out
    report = json.loads(first.read_bytes())
    assert evaluate_collection(path, annotations, repeat) == report
    assert first.read_bytes() == repeat.read_bytes()
    assert (report["corpus"]["selected_document_count"], report["corpus"]["selected_page_count"]) == (8, 24)
    test = report["splits"]["test"]
    assert test["answerable_in_scope"] == 14 and test["unanswerable_in_scope"] == 4
    assert test["qa"]["full"]["heuristic"]["citation_count"] > 0
    assert test["qa"]["full"]["heuristic"]["citation_integrity"] == 1
    assert all(stats["outside_count"] == 0 for stats in test["search"].values())
    assert set(report["scope_comparison"]) == {"document", "several", "collection"}
    assert all(row["question_count"] == 4 for row in report["scope_comparison"].values())
    outside = next(row for row in test["questions"] if row["category"] == "outside_scope")
    assert outside["answerable_in_collection"] and not outside["answerable_in_scope"]
    assert outside["collection_gold"] and outside["gold_answers"] == []
    assert main([*args, str(path)]) == 1
    assert all(file.read_bytes() == raw for file, raw in before.items())


def test_transfer_check_uses_real_checkpoint_and_audit(benchmark, trained, tmp_path):
    path, annotations = benchmark
    _, dataset, checkpoint = trained
    evaluate_answer_ranker(dataset, checkpoint, tmp_path / "single_page_report.json")
    result = evaluate_collection(path, annotations, tmp_path / "collection_result.json",
                                 checkpoint=checkpoint, training_data=dataset)
    assert result["neural_transfer"]["experimental"]
    assert result["neural_transfer"]["independence"]["checked_training_questions"] == 60
    test = result["splits"]["test"]["qa"]
    assert test["raw"]["neural"]["citation_integrity"] == 1
    assert test["full"]["neural"]["outside_count"] == 0
