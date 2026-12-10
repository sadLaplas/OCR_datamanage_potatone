from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from pickle import UnpicklingError

import torch

from .answer_candidates import positive_int, read_answer_json
from .answer_ranking import select_answers
from .bm25_search import finite_number
from .ranker_data import digest, ranker_settings
from .ranker_features import check_features, feature_schema
from .ranker_model import ARCHITECTURE, AnswerRanker, ranker_device
from .search_corpus import TOKENIZER_MODES, valid_id
from .tfidf_search import SearchError


CALIBRATION_FILE = "ranker_calibration.json"
THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


@dataclass(frozen=True, slots=True)
class LoadedRanker:
    path: Path
    sha256: str
    dataset_id: str
    settings: dict
    model: AnswerRanker
    device: torch.device


def load_neural_ranker(
    checkpoint: str | Path, *, device: str = "cpu", settings: dict | None = None,
) -> LoadedRanker:
    path = Path(checkpoint).expanduser().resolve()
    if not path.is_file():
        raise SearchError(f"Checkpoint ранжировщика не найден: {path}.")
    try:
        raw = path.read_bytes()
        payload = torch.load(BytesIO(raw), weights_only=True, map_location="cpu")
    except (OSError, RuntimeError, EOFError, ValueError, UnpicklingError) as error:
        raise SearchError("Не удалось безопасно прочитать checkpoint ранжировщика.") from error
    if not isinstance(payload, dict) or payload.get("architecture") != ARCHITECTURE:
        raise SearchError("Checkpoint не относится к этой модели ранжирования.")
    if any(payload.get(key) != value or type(payload.get(key)) is not type(value)
           for key, value in feature_schema().items()):
        raise SearchError("Схема признаков checkpoint не совпала.")
    config = payload.get("settings")
    if (not isinstance(config, dict) or config.get("algorithm") not in ("tfidf", "bm25")
            or config.get("tokenizer") not in TOKENIZER_MODES):
        raise SearchError("Настройки поиска в checkpoint повреждены.")
    positive_int(config.get("top_k"), "Число фрагментов в checkpoint")
    if config != ranker_settings(config["algorithm"], config["tokenizer"], config["top_k"]):
        raise SearchError("Правила подготовки кандидатов в checkpoint не совпали.")
    if settings is not None and config != settings:
        raise SearchError("Параметры запроса не совпали с настройками обучения ранжировщика.")
    params, state = payload.get("architecture_params"), payload.get("model_state_dict")
    if (not isinstance(params, dict) or set(params) != {"dropout"} or not isinstance(state, dict)
            or not state or not valid_id(payload.get("dataset_id"))
            or any(not isinstance(value, torch.Tensor) or value.dtype != torch.float32 or not torch.isfinite(value).all()
                   for value in state.values())):
        raise SearchError("В checkpoint нет корректных весов или метаданных ранжировщика.")
    actual_device = ranker_device(device)
    model = AnswerRanker(params["dropout"])
    try:
        model.load_state_dict(state, strict=True)
        model.to(actual_device).eval()
    except RuntimeError as error:
        raise SearchError("Веса checkpoint не подходят к модели ранжирования.") from error
    return LoadedRanker(path, digest(raw), payload["dataset_id"], config, model, actual_device)


def neural_order(ranker: LoadedRanker, candidates: list[dict]) -> list[dict]:
    if not candidates:
        return []
    for row in candidates:
        check_features(row.get("features"))
        positive_int(row.get("retrieval_rank"), "Позиция фрагмента")
    batch = torch.tensor([row["features"] for row in candidates], dtype=torch.float32, device=ranker.device)
    with torch.inference_mode():
        logits = ranker.model(batch)
        if not torch.isfinite(logits).all():
            raise SearchError("Модель вернула нечисловые оценки.")
        values = list(zip(logits.cpu().tolist(), torch.sigmoid(logits).cpu().tolist()))
    rows = [{**row, "neural_logit": logit, "neural_score": score}
            for row, (logit, score) in zip(candidates, values)]
    # При равных logits сохраняем исходный порядок после позиции поиска.
    return sorted(rows, key=lambda row: (-row["neural_logit"], row["retrieval_rank"]))


def select_neural_answers(ranked: list[dict], threshold: float, top_answers: int = 3) -> list[dict]:
    if not finite_number(threshold) or not 0 <= threshold <= 1:
        raise SearchError("Порог модели должен быть конечным числом от 0 до 1.")
    return select_answers([row for row in ranked if row["neural_score"] >= threshold], top_answers)


def read_calibration(ranker: LoadedRanker) -> dict:
    path = ranker.path.with_name(CALIBRATION_FILE)
    if not path.is_file():
        raise SearchError("Нет порога модели. Сначала запустите evaluate-answer-ranker для этого checkpoint.")
    value = read_answer_json(path)
    threshold = value.get("threshold")
    if (value.get("checkpoint_sha256") != ranker.sha256 or value.get("dataset_id") != ranker.dataset_id
            or value.get("settings") != ranker.settings or value.get("split") != "dev"
            or not finite_number(threshold) or threshold not in THRESHOLDS):
        raise SearchError("Порог не соответствует checkpoint и его настройкам.")
    return value
