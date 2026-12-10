from __future__ import annotations

import math
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .answer_candidates import positive_int, save_answer_json
from .bm25_search import finite_number
from .ranker_features import feature_schema
from .ranker_model import ARCHITECTURE, AnswerRanker, ranker_device
from .ranker_records import load_ranker_data, load_ranker_split
from .tfidf_search import SearchError


class QuestionGroups(Dataset):
    def __init__(self, grouped: dict[str, list[dict]]) -> None:
        self.groups = [(qid, rows) for qid, rows in grouped.items() if rows]

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int):
        qid, rows = self.groups[index]
        return qid, torch.tensor([row["features"] for row in rows], dtype=torch.float32), torch.tensor(
            [row["label"] for row in rows], dtype=torch.float32,
        )


def collate_questions(batch: list[tuple]) -> tuple:
    return ([row[0] for row in batch], [len(row[2]) for row in batch],
            torch.cat([row[1] for row in batch]), torch.cat([row[2] for row in batch]))


def question_loss(criterion: nn.Module, logits: torch.Tensor, labels: torch.Tensor, sizes: list[int]) -> torch.Tensor:
    if (logits.shape != labels.shape or logits.ndim != 1 or not sizes or any(size <= 0 for size in sizes)
            or sum(sizes) != labels.numel()):
        raise SearchError("Logits, метки и размеры групп не совпали.")
    # Сначала среднее внутри вопроса, затем одинаковый вес каждого вопроса.
    return torch.stack([loss.mean() for loss in criterion(logits, labels).split(sizes)]).mean()


def positive_weight(grouped: dict[str, list[dict]]) -> float:
    positive = sum(sum(row["label"] for row in rows) / len(rows) for rows in grouped.values() if rows)
    negative = sum(sum(not row["label"] for row in rows) / len(rows) for rows in grouped.values() if rows)
    if not positive or not negative:
        raise SearchError("Train должен содержать положительные и отрицательные пары.")
    return negative / positive


def training_metrics(questions: list[dict], predictions: dict[str, list[tuple[float, int]]]) -> dict:
    ranks, available = [], 0
    for row in questions:
        if not row["answerable"]:
            continue
        ranked = sorted(predictions.get(row["question_id"], []), key=lambda item: -item[0])
        available += any(label for _, label in ranked)
        ranks.append(next((i for i, (_, label) in enumerate(ranked[:3], 1) if label), 0))
    if not ranks:
        raise SearchError("В dev нет отвечаемых вопросов.")
    n = len(ranks)
    return {"hit_at_1": sum(rank == 1 for rank in ranks) / n,
            "hit_at_3": sum(rank > 0 for rank in ranks) / n,
            "mrr_at_3": sum(1 / rank for rank in ranks if rank) / n, "candidate_recall": available / n}


def run_ranker_epoch(model, loader, criterion, device, optimizer=None, progress: str | None = None) -> tuple:
    training = optimizer is not None
    model.train(training)
    predictions, accumulated, question_count = {}, 0.0, 0
    with torch.set_grad_enabled(training), tqdm(loader, desc=progress, disable=progress is None) as batches:
        for qids, sizes, features, labels in batches:
            features, labels = features.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = question_loss(criterion, logits, labels, sizes)
            if not torch.isfinite(loss) or not torch.isfinite(logits).all():
                raise SearchError("Получились нечисловые оценки или loss.")
            if training:
                loss.backward()
                if any(parameter.grad is None or not torch.isfinite(parameter.grad).all()
                       for parameter in model.parameters()):
                    raise SearchError("В обучении получились неверные градиенты.")
                optimizer.step()
            else:
                for qid, scores, target in zip(qids, logits.cpu().split(sizes), labels.cpu().split(sizes)):
                    predictions[qid] = list(zip(scores.tolist(), map(int, target.tolist())))
            accumulated += loss.item() * len(qids)
            question_count += len(qids)
            if progress is not None:
                batches.set_postfix(loss=f"{loss.item():.4f}", mean=f"{accumulated / question_count:.4f}")
    if not question_count:
        raise SearchError("В выборке нет кандидатов.")
    return accumulated / question_count, predictions


def train_answer_ranker(
    dataset: str | Path, output: str | Path, *, device: str = "cpu", epochs: int = 30,
    batch_size: int = 8, learning_rate: float = 0.001, patience: int = 5,
    seed: int = 42, dropout: float = 0.1, progress: bool = True,
) -> dict:
    positive_int(epochs, "Число эпох")
    positive_int(batch_size, "Размер батча")
    positive_int(patience, "Терпение")
    if not finite_number(learning_rate) or learning_rate <= 0:
        raise SearchError("Скорость обучения должна быть конечной и больше нуля.")
    if type(seed) is not int or not 0 <= seed < 2 ** 32:
        raise SearchError("Seed должен быть целым числом от 0 до 2³²−1.")
    actual_device = ranker_device(device)
    random.seed(seed)
    torch.manual_seed(seed)
    model = AnswerRanker(dropout).to(actual_device)
    data = load_ranker_data(dataset)
    # Test-файлы не читаются ни при обучении, ни при выборе эпохи.
    _, train = load_ranker_split(data, "train")
    dev_questions, dev = load_ranker_split(data, "dev")
    weight = positive_weight(train)
    train_loader = DataLoader(QuestionGroups(train), batch_size=batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(seed), collate_fn=collate_questions)
    dev_loader = DataLoader(QuestionGroups(dev), batch_size=batch_size, collate_fn=collate_questions)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=actual_device), reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0001)
    config = {"device": device, "epochs": epochs, "batch_size_questions": batch_size, "learning_rate": learning_rate,
              "weight_decay": 0.0001, "patience": patience, "seed": seed, "pos_weight": weight}
    out = Path(output).expanduser()
    try:
        out.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        raise SearchError(f"Не удалось создать новую папку обучения: {out}.") from error
    history, best_key, best, weights = [], (-math.inf, -math.inf), {}, {}
    reason = "epoch_limit"
    initial_loss, _ = run_ranker_epoch(model, train_loader, criterion, actual_device)
    for epoch in range(1, epochs + 1):
        train_loss, _ = run_ranker_epoch(model, train_loader, criterion, actual_device, optimizer,
                                         f"Эпоха {epoch}/{epochs}" if progress else None)
        dev_loss, scores = run_ranker_epoch(model, dev_loader, criterion, actual_device)
        metrics = training_metrics(dev_questions, scores)
        record = {"epoch": epoch, "train_loss": train_loss, "dev_loss": dev_loss,
                  "learning_rate": learning_rate, **{f"dev_{key}": val for key, val in metrics.items()}}
        history.append(record)
        key = (metrics["mrr_at_3"], -dev_loss)
        if key > best_key:
            best_key, best = key, record
            weights = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        if progress:
            print(f"Эпоха {epoch}/{epochs} | train loss: {train_loss:.4f} | dev loss: {dev_loss:.4f} | "
                  f"MRR@3: {metrics['mrr_at_3']:.4f}")
        if epoch - best["epoch"] >= patience:
            reason = "early_stopping"
            break
    try:
        with (out / "best_model.pt").open("xb") as file:
            torch.save({
                "model_state_dict": weights, "architecture": ARCHITECTURE, "architecture_params": {"dropout": dropout},
                **feature_schema(), "settings": data.meta["settings"], "dataset_id": data.meta["dataset_id"],
                "best": best, "training": config,
            }, file)
    except (OSError, RuntimeError) as error:
        raise SearchError(f"Не удалось сохранить checkpoint: {out}.") from error
    report = {"best": best, "history": history, "stopped_by": reason, "initial_train_loss": initial_loss,
              "parameter_count": sum(p.numel() for p in model.parameters()), "training": config,
              "dataset_id": data.meta["dataset_id"]}
    save_answer_json(report, out / "training_history.json", ())
    return report
