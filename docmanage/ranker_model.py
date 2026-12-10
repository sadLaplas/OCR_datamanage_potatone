from __future__ import annotations

import torch
from torch import nn

from .bm25_search import finite_number
from .ranker_features import FEATURE_NAMES
from .tfidf_search import SearchError


ARCHITECTURE = "answer_ranker_mlp"


class AnswerRanker(nn.Module):
    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        if not finite_number(dropout) or not 0 <= dropout < 1:
            raise SearchError("Dropout должен быть числом от 0 до 1, не включая 1.")
        self.layers = nn.Sequential(
            nn.Linear(len(FEATURE_NAMES), 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES) or features.dtype != torch.float32:
            raise SearchError("Модель ждёт матрицу float32 с 12 признаками.")
        return self.layers(features).squeeze(-1)


def ranker_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if name == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if name not in ("cpu", "cuda", "mps"):
        raise SearchError("Устройство: cpu, cuda или mps.")
    raise SearchError(f"Устройство {name} недоступно.")
