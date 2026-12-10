import json
from pathlib import Path

import pytest
import torch

from docmanage.cli import main
from docmanage.question_answering import answer_question
from docmanage.ranker_data import prepare_ranker_dataset, ranker_settings
from docmanage.ranker_evaluation import aggregate_answers, choose_threshold, evaluate_answer_ranker
from docmanage.ranker_features import check_features
from docmanage.ranker_inference import load_neural_ranker, neural_order, read_calibration, select_neural_answers
from docmanage.ranker_training import train_answer_ranker
from docmanage.tfidf_search import SearchError
from tests.test_ranker_data import MANIFEST


FIXTURES = Path(__file__).with_name("qa_fixtures")


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("ranker-trained")
    data = root / "data"
    model = root / "model"
    prepare_ranker_dataset(MANIFEST, data)
    train_answer_ranker(data, model, progress=False)
    return root, data, model / "best_model.pt"


@pytest.mark.parametrize("damage", ["schema", "architecture", "settings", "weights", "nan"])
def test_loader_rejects_bad_checkpoint(trained, tmp_path, damage):
    _, _, checkpoint = trained
    broken = tmp_path / "weights.pt"
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if damage == "schema":
        payload["feature_names"].reverse()
    elif damage == "architecture":
        payload["architecture"] = "ocr"
    elif damage == "settings":
        payload["settings"]["max_candidates"] += 1
    elif damage == "weights":
        payload["model_state_dict"].pop("layers.0.weight")
    else:
        payload["model_state_dict"]["layers.0.weight"][0, 0] = float("nan")
    torch.save(payload, broken)
    with pytest.raises(SearchError):
        load_neural_ranker(broken)


def test_loader_failures_are_clear(trained, tmp_path):
    _, _, checkpoint = trained
    with pytest.raises(SearchError, match="не найден"):
        load_neural_ranker(tmp_path / "missing.pt")
    broken = tmp_path / "broken.pt"
    broken.write_bytes(b"not weights")
    with pytest.raises(SearchError, match="безопасно"):
        load_neural_ranker(broken)
    with pytest.raises(SearchError, match="настройками обучения"):
        load_neural_ranker(checkpoint, settings=ranker_settings("bm25", "stem", 5))


def row(cid, score=0.6, rank=1, block="b", start=0, end=20):
    return {"candidate_id": cid, "retrieval_rank": rank, "features": [0.2] * 12,
            "neural_score": score, "block_id": block, "start_char": start, "end_char": end,
            "coverage": 1.0, "matched_terms": ["пример"]}


def test_batch_scores_and_ties_preserve_ids(trained):
    _, _, checkpoint = trained
    model = load_neural_ranker(checkpoint)
    candidates = [row("c2", rank=2), row("c3"), row("c1")]
    predictions = neural_order(model, candidates)
    assert [item["candidate_id"] for item in predictions] == ["c3", "c1", "c2"]
    assert len({item["neural_logit"] for item in predictions}) == 1
    assert all(0 <= item["neural_score"] <= 1 for item in predictions)
    assert not model.model.training and predictions == neural_order(model, candidates)
    assert neural_order(model, []) == []


def test_threshold_and_metrics_are_grouped_with_separate_negatives():
    gold = {"block_id": "b", "start_char": 5, "end_char": 15}
    pos = {"answerable": True, "split": "dev", "gold_answers": [gold]}
    neg = {"answerable": False, "split": "dev", "gold_answers": []}
    threshold, trials = choose_threshold([(pos, [row("a", 0.75)]), (neg, [row("b", 0.5)])])
    assert len(trials) == 7 and threshold == 0.7
    with pytest.raises(SearchError):
        choose_threshold([({**pos, "split": "test"}, [row("a")]), (neg, [])])
    assert choose_threshold([(pos, [row("a")])]) == (0.5, [])
    result = aggregate_answers([(pos, [row("a")]), (pos, []), (neg, [])])
    assert result["hit_at_1"] == 0.5 and result["answerable_abstention_rate"] == 0.5
    assert result["span_f1"] == pytest.approx(1 / 3)
    assert result["output_coverage"] == pytest.approx(1 / 3) and result["no_answer_accuracy"] == 1
    assert aggregate_answers([])["hit_at_1"] is None
    assert select_neural_answers([row("a", 0.59)], 0.6) == []


def test_cli_evaluates_once_per_checkpoint_and_ask_does_not_change_source(trained, tmp_path, capsys):
    _, data, checkpoint = trained
    report_path, repeat_path = tmp_path / "eval.json", tmp_path / "repeat.json"
    assert main(["evaluate-answer-ranker", "--dataset", str(data), "--checkpoint", str(checkpoint),
                 "--output", str(report_path)]) == 0
    assert "Полная выдача" in capsys.readouterr().out
    report = json.loads(report_path.read_bytes())
    assert evaluate_answer_ranker(data, checkpoint, repeat_path) == report
    assert report_path.read_bytes() == repeat_path.read_bytes()
    assert report["split"] == "test" and report["calibration"]["split"] == "dev"
    assert (report["answerable"], report["unanswerable"], report["source_count"]) == (9, 3, 3)
    assert set(report["raw"]) == set(report["full"]) == {"retrieval", "heuristic", "neural"}
    assert report["candidate_recall"] == 1
    for question in report["questions"]:
        pool = {row["candidate_id"] for row in question["candidates"]}
        assert all(row["candidate_id"] in pool for mode in question["full"].values() for row in mode)

    chunks = FIXTURES / "page_chunks.json"
    structure = FIXTURES / "page_structure.json"
    data_before = [path.read_bytes() for path in (chunks, structure, checkpoint)]
    output = tmp_path / "qa.json"
    assert main(["ask", "--chunks", str(chunks), "--question", "Что такое OCR?", "--ranker", "neural",
                 "--ranker-checkpoint", str(checkpoint), "--output", str(output)]) == 0
    assert "оценка нейросети" in capsys.readouterr().out
    ask = json.loads(output.read_bytes())
    assert ask["ranker"]["threshold"] == read_calibration(load_neural_ranker(checkpoint))["threshold"]
    candidate = ask["answers"][0]
    original = json.loads(data_before[1])["blocks"][0]
    assert candidate["text"] == original["text"][candidate["start_char"]:candidate["end_char"]]
    assert candidate["line_ids"] == ["line_1_1"] and candidate["rank"] == 1
    assert candidate["neural_score"] >= ask["ranker"]["threshold"]
    check_features(candidate["features"])
    assert data_before == [path.read_bytes() for path in (chunks, structure, checkpoint)]
    heuristic = answer_question(chunks, "Что такое OCR?")
    assert heuristic["ranker"] == {"type": "heuristic"}
    assert "neural_score" not in heuristic["answers"][0]
    assert answer_question(chunks, "Что и как?", ranker="neural",
                           ranker_checkpoint=checkpoint)["answers"] == []


def test_neural_never_falls_back_to_heuristic(trained, tmp_path):
    _, _, checkpoint = trained
    chunks = FIXTURES / "page_chunks.json"
    with pytest.raises(SearchError, match="ranker-checkpoint"):
        answer_question(chunks, "Что такое OCR?", ranker="neural")
    copied = tmp_path / "best_model.pt"
    copied.write_bytes(checkpoint.read_bytes())
    with pytest.raises(SearchError, match="Нет порога"):
        answer_question(chunks, "Что такое OCR?", ranker="neural", ranker_checkpoint=copied)
