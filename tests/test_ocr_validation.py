from pathlib import Path

import pytest
import torch

from docmanage.ocr_dataset import OcrCharset, OcrDatasetError, load_samples
from docmanage.ocr_evaluation import OcrEvaluationError, greedy_decode_logits
from docmanage.ocr_inference import OcrInferenceError, load_checkpoint
from docmanage.ocr_line_check import OcrLineCheckError, load_ground_truth
from docmanage.ocr_model import OcrCrnnModel, OcrModelConfig
from docmanage.ocr_training import OcrTrainingError, compute_ctc_batch_loss, prepare_ctc_batch


@pytest.mark.parametrize("characters", [("а", "а"), ("аб",)])
def test_charset_rejects_invalid_symbols(characters) -> None:
    with pytest.raises(OcrDatasetError):
        OcrCharset(characters)


def test_annotations_reject_non_object(tmp_path: Path) -> None:
    (tmp_path / "train.jsonl").write_text("[]", encoding="utf-8")
    with pytest.raises(OcrDatasetError, match="объектом JSON"):
        load_samples(tmp_path, "train")


@pytest.mark.parametrize("content", ["[]", '{"image": "a.png", "text": "а"}\n' * 2])
def test_ground_truth_rejects_invalid_records(tmp_path: Path, content: str) -> None:
    path = tmp_path / "truth.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(OcrLineCheckError):
        load_ground_truth(path, tmp_path, [tmp_path / "a.png"])


def test_checkpoint_reports_corrupted_file(tmp_path: Path) -> None:
    path = tmp_path / "bad.pt"
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(OcrInferenceError, match="загрузить checkpoint"):
        load_checkpoint(path, torch.device("cpu"))


@pytest.mark.parametrize("length", [-1, 4])
def test_decode_checks_sequence_bounds(length: int) -> None:
    with pytest.raises(OcrEvaluationError, match="границы"):
        greedy_decode_logits(torch.zeros(1, 3, 2), torch.tensor([length]), OcrCharset(("а",)))


def make_batch() -> dict:
    return {
        "images": torch.ones(1, 1, 32, 8),
        "image_widths": torch.tensor([8]),
        "targets": torch.tensor([1, 1]),
        "target_lengths": torch.tensor([2]),
    }


def test_ctc_checks_repeated_symbols_need_extra_step() -> None:
    model = OcrCrnnModel(
        OcrModelConfig(conv_channels=(4, 4, 4, 4), lstm_hidden_size=4, lstm_num_layers=1),
        num_classes=2,
    )
    with pytest.raises(OcrTrainingError, match="повторяющихся"):
        compute_ctc_batch_loss(model, make_batch(), torch.nn.CTCLoss(), torch.device("cpu"))


def test_ctc_checks_concatenated_target_size() -> None:
    batch = make_batch()
    batch["target_lengths"] = torch.tensor([1])
    with pytest.raises(OcrTrainingError, match="числом символов"):
        prepare_ctc_batch(batch, torch.device("cpu"))
