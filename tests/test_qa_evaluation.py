import json
from pathlib import Path

import pytest

from docmanage.answer_candidates import load_answer_source
from docmanage.cli import main
from docmanage.qa_evaluation import covers, evaluate_qa, load_questions, measure_answer, span_f1, summarize
from docmanage.text_chunking import chunk_page_structure
from docmanage.tfidf_search import SearchError


FIXTURES = Path(__file__).with_name("qa_fixtures")


def span(start, end, block="b"):
    return {"start_char": start, "end_char": end, "block_id": block}


@pytest.mark.parametrize(("prediction", "gold", "expected"), [
    (span(0, 20), span(5, 15), 2 / 3), (span(5, 15), span(0, 20), 2 / 3),
    (span(0, 10), span(5, 15), 0.5), (span(1, 10), span(1, 10), 1),
    (span(0, 4), span(5, 15), 0), (span(0, 20), span(5, 15, "other"), 0),
])
def test_span_f1(prediction, gold, expected):
    assert span_f1(prediction, gold) == pytest.approx(expected)


def test_top3_coverage_is_different_from_exact_first_span():
    gold = [span(10, 20), span(20, 25, "alternative")]
    predictions = [span(10, 14), span(0, 24, "alternative"), span(9, 21)]
    assert not covers(predictions[0], gold[0])
    assert not covers(predictions[1], gold[1])
    metrics = measure_answer(predictions, gold)
    assert metrics["first_relevant_rank"] == 3 and metrics["rr_at_3"] == pytest.approx(1 / 3)
    assert metrics["hit_at_3"] and not metrics["hit_at_1"] and not metrics["exact_span_match"]
    assert metrics["span_f1"] == pytest.approx(4 / 7)
    assert measure_answer([predictions[0]] * 3 + [gold[0]], gold)["first_relevant_rank"] is None
    assert measure_answer([], gold)["span_f1"] == 0
    assert measure_answer([gold[1]], gold)["exact_span_match"]
    assert summarize([])["full"]["no_answer_accuracy"] is None


@pytest.mark.parametrize("damage", ["duplicate", "bad_range", "bad_text", "bad_split", "no_answer", "unknown_block"])
def test_bad_gold_is_rejected(tmp_path, damage):
    path = tmp_path / "questions.json"
    payload = json.loads((FIXTURES / "questions.json").read_bytes())
    row = payload["questions"][1]
    answer, = row["gold_answers"]
    if damage == "duplicate":
        row["question_id"] = payload["questions"][0]["question_id"]
    elif damage == "bad_range":
        answer["end_char"] = answer["start_char"]
    elif damage == "bad_text":
        answer["text"] = "подмена"
    elif damage == "bad_split":
        row["split"] = "validation"
    elif damage == "no_answer":
        row["answerable"] = False
    else:
        answer["block_id"] = "absent"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SearchError):
        load_questions(load_answer_source(FIXTURES / "page_chunks.json"), path)


def test_evaluation_cli_is_reproducible_has_separate_splits_and_protects_inputs(tmp_path, capsys):
    chunks, structure, questions = [FIXTURES / name for name in ("page_chunks.json", "page_structure.json", "questions.json")]
    originals = [path.read_bytes() for path in (chunks, structure, questions)]
    supplied = json.loads(originals[0])
    rebuilt = chunk_page_structure(json.loads(originals[1]), supplied["max_chars"])
    assert len(rebuilt) == len(supplied["chunks"])
    assert all({**row, "chunk_id": original["chunk_id"]} == original
               for row, original in zip(rebuilt, supplied["chunks"]))
    output = tmp_path / "qa_evaluation.json"
    args = ["evaluate-qa", "--chunks", str(chunks), "--questions", str(questions), "--output"]
    assert main([*args, str(output)]) == 0
    assert "Проверено вопросов: 36" in capsys.readouterr().out
    report = json.loads(output.read_bytes())
    assert report == evaluate_qa(chunks, questions)
    assert json.dumps(report, allow_nan=False)
    assert report["block_count"] == 24 and report["chunk_count"] == 55
    dev, test = (report["splits"][name] for name in ("dev", "test"))
    assert [len(dev["questions"]), len(test["questions"])] == [22, 14]
    assert test["metrics"]["answerable_count"] == 11 and test["metrics"]["unanswerable_count"] == 3
    assert {row["question_id"] for row in dev["questions"]}.isdisjoint(row["question_id"] for row in test["questions"])
    blocks = {block["block_id"]: block["text"] for block in json.loads(originals[1])["blocks"]}
    for row in test["questions"]:
        pool = {item["candidate_id"] for item in row["candidates"]}
        for answers in row["answers"].values():
            assert {item["candidate_id"] for item in answers} <= pool
            for item in answers:
                assert blocks[item["block_id"]][item["start_char"]:item["end_char"]] == item["text"]
    assert test["metrics"]["baseline"]["hit_rate_at_3"] == pytest.approx(10 / 11)
    assert test["metrics"]["full"]["no_answer_accuracy"] == pytest.approx(1)
    for path in (chunks, structure, questions, output):
        assert main([*args, str(path)]) == 1
    assert [path.read_bytes() for path in (chunks, structure, questions)] == originals
