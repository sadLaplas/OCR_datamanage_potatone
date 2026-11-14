import json
from types import SimpleNamespace
import pytest
import torch
from PIL import Image, ImageDraw

from docmanage.config import ConfigError, load_config
from docmanage.documents import DocumentRegistrationError, load_manifest
from docmanage.image_preprocessing import preprocess_image
from docmanage.ocr_dataset import OcrCharset
from docmanage.ocr_dataset_generation import OcrDatasetError, generate_ocr_dataset, validate_generation_params
from docmanage.ocr_inference import OcrInferenceError, save_inference_result, run_ocr_line_inference_with_session
from docmanage.ocr_line_check import OcrLineCheckError, run_line_folder_check
from docmanage.ocr_model import OcrCrnnModel, OcrModelConfig, OcrModelError
from docmanage.ocr_training import train_one_epoch, validate_one_epoch
from docmanage.page_ocr import PageOcrError, read_bbox, read_manifest_lines


@pytest.mark.parametrize("loader,error", [(load_config, ConfigError), (load_manifest, DocumentRegistrationError)])
def test_non_utf8_input_has_readable_error(tmp_path, loader, error):
    source = tmp_path / "broken"
    source.write_bytes(b"\xff\xfe")
    with pytest.raises(error, match="прочитать"):
        loader(source)


def test_preprocessing_does_not_erase_black_text(tmp_path):
    from tests.test_image_preprocessing import prepare_test_config

    source = tmp_path / "scan.png"
    with Image.new("L", (120, 60), 255) as image:
        ImageDraw.Draw(image).rectangle((10, 20, 100, 35), fill=0)
        image.save(source)
    result = preprocess_image(prepare_test_config(tmp_path), str(source))
    with Image.open(result.preprocessed_image_path) as prepared:
        assert set(prepared.getdata()) == {0, 255}
        assert prepared.getpixel((50, 25)) == 0


@pytest.mark.parametrize("bbox", [[0, 0, 1.9, 10], [0, 0, float("inf"), 10], [False, 0, 10, 10], [-1, 0, 10, 10]])
def test_page_manifest_does_not_silently_convert_coordinates(bbox):
    with pytest.raises(PageOcrError, match="bbox"):
        read_bbox({"bbox": bbox})


def test_page_manifest_rejects_duplicate_ids(tmp_path):
    line = {"line_id": "same", "image_path": "line.png", "bbox": [0, 0, 20, 10]}
    with pytest.raises(PageOcrError, match="Повторяется"):
        read_manifest_lines({"lines": [line, line]}, tmp_path / "manifest.json")


@pytest.mark.parametrize("target", ["image.png", "model.pt"])
def test_inference_result_cannot_overwrite_input(tmp_path, target):
    image = tmp_path / "image.png"
    checkpoint = tmp_path / "model.pt"
    image.write_bytes(b"original image")
    checkpoint.write_bytes(b"original weights")
    with pytest.raises(OcrInferenceError, match="поверх"):
        save_inference_result(tmp_path / target, image, checkpoint, "текст")
    assert image.read_bytes() == b"original image"
    assert checkpoint.read_bytes() == b"original weights"


def test_generator_preserves_existing_dataset(tmp_path):
    from tests.test_ocr_dataset_generation import prepare_test_config

    config = prepare_test_config(tmp_path)
    dataset = tmp_path / "dataset"
    result = generate_ocr_dataset(config, output_dir=dataset, demo=True)
    before = {p.relative_to(dataset): p.read_bytes() for p in dataset.rglob("*") if p.is_file()}
    with pytest.raises(OcrDatasetError, match="уже есть датасет"):
        generate_ocr_dataset(config, output_dir=dataset, demo=True, seed=123)
    assert {p.relative_to(dataset): p.read_bytes() for p in dataset.rglob("*") if p.is_file()} == before
    assert json.loads(result.metadata_path.read_text())["seed"] == 42


@pytest.mark.parametrize("shape", [(0, 1, 32, 20), (1, 1, 8, 20), (1, 1, 32, 2)])
def test_model_rejects_invalid_image_size(shape):
    model = OcrCrnnModel(OcrModelConfig(), 2)
    with pytest.raises(OcrModelError, match="слишком маленькие"):
        model(torch.ones(shape))


def test_epoch_losses_are_weighted_by_number_of_lines(tmp_path, monkeypatch):
    model = torch.nn.Linear(1, 1)
    batches = [
        {"images": torch.ones(size, 1, 32, 8), "texts": ["а"] * size, "sample_ids": [str(i) for i in range(size)]}
        for size in (2, 1)
    ]

    def loss_for_batch(model, batch, criterion, device):
        value = 2.0 if len(batch["images"]) == 2 else 8.0
        return model.weight.sum() * 0 + value

    def output_for_batch(model, batch, criterion, device):
        size = len(batch["images"])
        logits = torch.tensor([[[0.0, 1.0]]]).repeat(size, 1, 1)
        return loss_for_batch(model, batch, criterion, device), logits, torch.ones(size, dtype=torch.long)

    monkeypatch.setattr("docmanage.ocr_training.compute_ctc_batch_loss", loss_for_batch)
    monkeypatch.setattr("docmanage.ocr_training.compute_ctc_batch_output", output_for_batch)
    optimizer = torch.optim.Adam(model.parameters())
    train_loss = train_one_epoch(model, batches, torch.nn.CTCLoss(), optimizer, torch.device("cpu"), show_progress=False)
    validation = validate_one_epoch(model, batches, torch.nn.CTCLoss(), torch.device("cpu"), OcrCharset(("а",)), tmp_path, 1, show_progress=False)
    assert train_loss == pytest.approx(4.0)
    assert validation.val_loss == pytest.approx(4.0)


@pytest.mark.parametrize("count,ratio", [(2.5, 0.2), (True, 0.2), (3, float("nan")), (3, "0.2")])
def test_generator_rejects_invalid_parameter_types(count, ratio):
    with pytest.raises(OcrDatasetError):
        validate_generation_params(count, ratio)


def test_folder_report_cannot_overwrite_checkpoint(tmp_path):
    source = tmp_path / "line.png"
    with Image.new("L", (80, 32), 255) as image:
        image.save(source)
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"original weights")
    with pytest.raises(OcrLineCheckError, match="поверх"):
        run_line_folder_check(tmp_path, checkpoint, checkpoint)
    assert checkpoint.read_bytes() == b"original weights"


def test_inference_converts_forward_error_to_readable_error(tmp_path):
    class BrokenModel(torch.nn.Module):
        def forward(self, images, widths):
            raise RuntimeError("tensor mismatch")

    source = tmp_path / "line.png"
    with Image.new("L", (80, 32), 255) as image:
        image.save(source)
    session = SimpleNamespace(
        model=BrokenModel(), model_config=OcrModelConfig(), device=torch.device("cpu")
    )
    with pytest.raises(OcrInferenceError, match="обработать изображение строки"):
        run_ocr_line_inference_with_session(source, session)
