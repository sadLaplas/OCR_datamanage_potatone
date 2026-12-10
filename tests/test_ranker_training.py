import json
import math
from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from docmanage.cli import main
from docmanage.ranker_data import prepare_ranker_dataset
from docmanage.ranker_model import AnswerRanker, ranker_device
from docmanage.ranker_records import load_ranker_data, load_ranker_split
from docmanage.ranker_training import (
    QuestionGroups, collate_questions, positive_weight, question_loss, run_ranker_epoch,
    train_answer_ranker, training_metrics,
)
from docmanage.tfidf_search import SearchError
from tests.test_ranker_data import MANIFEST


@pytest.mark.parametrize("size", [1, 4])
def test_model_contract_and_state_dict(size):
    features = torch.rand(size, 12)
    model = AnswerRanker().eval()
    result = model(features)
    assert result.shape == (size,) and torch.isfinite(result).all()
    assert sum(p.numel() for p in model.parameters()) == 961
    replay = AnswerRanker().eval()
    replay.load_state_dict(model.state_dict(), strict=True)
    assert torch.equal(result, replay(features))
    with pytest.raises(SearchError):
        model(torch.ones(size, 11))
    with pytest.raises(SearchError):
        model(features.double())


def test_device_choices_and_dropout():
    assert ranker_device("cpu") == torch.device("cpu")
    with pytest.raises(SearchError):
        ranker_device("bad")
    with pytest.raises(SearchError):
        AnswerRanker(1)
    torch.manual_seed(42)
    model = AnswerRanker().train()
    sample = torch.ones(8, 12)
    assert not torch.equal(model(sample), model(sample))
    model.eval()
    assert torch.equal(model(sample), model(sample))


@pytest.mark.parametrize("name", ["cuda", "mps"])
def test_accelerator_forward_when_available(name):
    try:
        device = ranker_device(name)
    except SearchError:
        pytest.skip(f"{name} недоступно")
    assert torch.isfinite(AnswerRanker().to(device)(torch.ones(1, 12, device=device))).all()


def test_bce_averages_questions_and_handles_extreme_logits():
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    assert question_loss(criterion, torch.zeros(3), torch.tensor([1., 0., 0.]), [1, 2]).item() == pytest.approx(math.log(2))
    logits, labels = torch.tensor([0., 1000., 1000.]), torch.tensor([1., 1., 1.])
    assert question_loss(criterion, logits, labels, [1, 2]).item() == pytest.approx(math.log(2) / 2)
    weighted = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor(3.))
    assert question_loss(weighted, logits, labels, [1, 2]).item() == pytest.approx(3 * math.log(2) / 2)
    assert torch.isfinite(question_loss(criterion, -logits, labels, [1, 2]))
    with pytest.raises(SearchError):
        question_loss(criterion, logits[:, None], labels, [1, 2])


def test_train_gradients_and_tiny_overfit():
    torch.manual_seed(42)
    groups = {f"q{i}": [{"features": [0.1] * 12, "label": 0}, {"features": [0.9] * 12, "label": 1}] for i in range(10)}
    loader = DataLoader(QuestionGroups(groups), batch_size=6, collate_fn=collate_questions)
    model = AnswerRanker()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    cpu = torch.device("cpu")
    before = deepcopy(model.state_dict())
    start, _ = run_ranker_epoch(model, loader, criterion, cpu)
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())
    for _ in range(20):
        run_ranker_epoch(model, loader, criterion, cpu, optimizer)
    end, _ = run_ranker_epoch(model, loader, criterion, cpu)
    assert end < start / 4
    assert any(not torch.equal(value, before[key]) for key, value in model.state_dict().items())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_validation_ranks_per_question_including_missing_candidates():
    qs = [{"question_id": q, "answerable": True} for q in ["a", "b", "c"]]
    metrics = training_metrics(qs, {"a": [(9, 1)], "b": [(-1, 1), (2, 0)]})
    assert metrics == pytest.approx({"hit_at_1": 1 / 3, "hit_at_3": 2 / 3,
                                      "mrr_at_3": 0.5, "candidate_recall": 2 / 3})
    assert positive_weight({"q1": [{"label": 1}], "q2": [{"label": 0}] * 8}) == 1
    for groups in ({}, {"a": [{"label": 1}]}, {"b": [{"label": 0}]}):
        with pytest.raises(SearchError):
            positive_weight(groups)


@pytest.mark.parametrize("overrides", [{"epochs": 0}, {"batch_size": True}, {"learning_rate": float("nan")},
                                       {"seed": -1}, {"dropout": 1}, {"patience": 0}])
def test_training_rejects_bad_options(tmp_path, overrides):
    with pytest.raises(SearchError):
        train_answer_ranker(tmp_path, tmp_path / "out", **overrides)


def test_smoke_train_and_checkpoint_without_reading_test(tmp_path):
    dataset, output = tmp_path / "data", tmp_path / "model"
    prepare_ranker_dataset(MANIFEST, dataset)
    for name in ("test.jsonl", "test_questions.jsonl"):
        (dataset / name).unlink()
    assert main(["train-answer-ranker", "--dataset", str(dataset), "--output", str(output),
                 "--epochs", "2", "--no-progress"]) == 0
    report = json.loads((output / "training_history.json").read_bytes())
    checkpoint = torch.load(output / "best_model.pt", map_location="cpu", weights_only=True)
    assert checkpoint["best"] == report["best"] and report["parameter_count"] == 961
    assert report["best"] == max(report["history"], key=lambda row: (row["dev_mrr_at_3"], -row["dev_loss"]))
    model = AnswerRanker()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    assert torch.isfinite(model.eval()(torch.ones(1, 12))).all()
    with (dataset / "dev.jsonl").open("ab") as file:
        file.write(b"{}\n")
    with pytest.raises(SearchError, match="изменился"):
        load_ranker_split(load_ranker_data(dataset), "dev")


def test_early_stopping_keeps_earliest_exact_tie(tmp_path):
    dataset, output = tmp_path / "data", tmp_path / "model"
    prepare_ranker_dataset(MANIFEST, dataset)
    report = train_answer_ranker(dataset, output, epochs=6, patience=2, learning_rate=1e-50, progress=False)
    assert report["stopped_by"] == "early_stopping"
    assert report["best"]["epoch"] == 1 and len(report["history"]) == 3
