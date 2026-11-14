import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from docmanage.config import load_config, prepare_directories
from docmanage.line_extraction import LineExtractionError
from docmanage.page_image_ocr import PageImageOcrError, run_page_image_ocr
from tests.image_helpers import create_document_like_image
from tests.image_helpers import create_image


def test_existing_result_is_not_overwritten(tmp_path: Path) -> None:
    config = prepare_test_config(tmp_path)
    image_path = create_document_like_image(tmp_path / "page.png")
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    old_text = output_dir / "page_text.txt"
    old_text.write_text("старый результат", encoding="utf-8")
    with pytest.raises(PageImageOcrError, match="не пустая"):
        run_page_image_ocr(config, image_path, tmp_path / "model.pt", output_dir)
    assert old_text.read_text(encoding="utf-8") == "старый результат"


def test_real_line_extraction_preserves_text_order(tmp_path: Path, monkeypatch) -> None:
    config = prepare_test_config(tmp_path)
    image_path = create_document_like_image(tmp_path / "page.png")
    loads = []

    def load_session(*args, **kwargs):
        loads.append(True)
        return SimpleNamespace(checkpoint_path=tmp_path / "model.pt")

    monkeypatch.setattr("docmanage.page_ocr.load_ocr_inference_session", load_session)
    monkeypatch.setattr(
        "docmanage.page_ocr.run_ocr_line_inference_with_session",
        lambda image_path, session: SimpleNamespace(prediction=Path(image_path).stem),
    )
    result = run_page_image_ocr(config, image_path, tmp_path / "model.pt", tmp_path / "out", show_progress=False)
    payload = json.loads(result.page_text_json_path.read_text(encoding="utf-8"))
    manifest = json.loads(result.line_manifest_path.read_text(encoding="utf-8"))
    assert len(loads) == 1
    assert result.line_count == 8
    assert [line["line_id"] for line in payload["lines"]] == [line["line_id"] for line in manifest["lines"]]
    assert result.page_text_txt_path.read_text(encoding="utf-8") == payload["plain_text"] + "\n"
    for line in manifest["lines"]:
        assert Path(line["image_path"]).is_file()


def test_blank_page_does_not_load_model(tmp_path: Path, monkeypatch) -> None:
    config = prepare_test_config(tmp_path)
    image_path = create_image(tmp_path / "blank.png", size=(240, 320), mode="L", color=255)
    def fail_load(*args, **kwargs):
        pytest.fail("На пустой странице модель не должна загружаться")
    monkeypatch.setattr("docmanage.page_ocr.load_ocr_inference_session", fail_load)
    with pytest.raises(PageImageOcrError, match="Строки не найдены"):
        run_page_image_ocr(config, image_path, tmp_path / "model.pt", tmp_path / "out")
    assert not (tmp_path / "out" / "page_text.txt").exists()


def test_corrupted_page_has_clear_error(tmp_path: Path) -> None:
    config = prepare_test_config(tmp_path)
    image_path = tmp_path / "broken.png"
    image_path.write_bytes(b"not an image")
    with pytest.raises(PageImageOcrError, match="открыть изображение"):
        run_page_image_ocr(config, image_path, tmp_path / "model.pt", tmp_path / "out")


def test_page_image_ocr_calls_line_detection_and_page_ocr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = prepare_test_config(tmp_path)
    image_path = create_document_like_image(tmp_path / "page.png")
    checkpoint_path = tmp_path / "model.pt"
    checkpoint_path.write_bytes(b"fake")
    output_dir = tmp_path / "out"
    calls: list[str] = []

    def fake_extract(config, source, output_dir, params):
        calls.append("extract")
        lines_dir = Path(output_dir)
        lines_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = lines_dir / "line_manifest.json"
        preview_path = lines_dir / "lines_preview.png"
        manifest_path.write_text('{"lines": []}', encoding="utf-8")
        preview_path.write_bytes(b"preview")
        return SimpleNamespace(
            source_image_path=Path(source).resolve(),
            lines_dir=lines_dir,
            manifest_path=manifest_path,
            preview_path=preview_path,
            line_count=2,
        )

    def fake_page_ocr(manifest_path, checkpoint_path, output_dir, device_name, show_progress):
        calls.append("ocr")
        actual_output_dir = Path(output_dir)
        json_path = actual_output_dir / "page_text.json"
        text_path = actual_output_dir / "page_text.txt"
        json_path.write_text('{"plain_text": "one\\ntwo"}', encoding="utf-8")
        text_path.write_text("one\ntwo\n", encoding="utf-8")
        return SimpleNamespace(
            checkpoint_path=Path(checkpoint_path).resolve(),
            json_path=json_path,
            text_path=text_path,
            recognized_line_count=2,
            failed_line_count=0,
        )

    monkeypatch.setattr("docmanage.page_image_ocr.extract_page_lines", fake_extract)
    monkeypatch.setattr("docmanage.page_image_ocr.run_page_ocr_from_manifest", fake_page_ocr)

    result = run_page_image_ocr(
        config,
        image_path=image_path,
        checkpoint_path=checkpoint_path,
        output_dir=output_dir,
        show_progress=False,
    )
    run_manifest = json.loads(result.run_manifest_path.read_text(encoding="utf-8"))

    assert calls == ["extract", "ocr"]
    assert result.line_manifest_path.exists()
    assert result.page_text_json_path.exists()
    assert result.page_text_txt_path.exists()
    assert result.run_manifest_path.exists()
    assert run_manifest["line_count"] == 2
    assert run_manifest["failed_line_count"] == 0
    assert run_manifest["line_manifest_path"] == str(result.line_manifest_path)


def test_page_image_ocr_stops_when_lines_are_not_found(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = prepare_test_config(tmp_path)
    image_path = create_document_like_image(tmp_path / "page.png")
    checkpoint_path = tmp_path / "model.pt"
    checkpoint_path.write_bytes(b"fake")

    def fake_extract(*_args, **_kwargs):
        raise LineExtractionError("Строки не найдены")

    def fake_page_ocr(*_args, **_kwargs):
        raise AssertionError("OCR не должен запускаться")

    monkeypatch.setattr("docmanage.page_image_ocr.extract_page_lines", fake_extract)
    monkeypatch.setattr("docmanage.page_image_ocr.run_page_ocr_from_manifest", fake_page_ocr)

    with pytest.raises(PageImageOcrError, match="OCR не запускался"):
        run_page_image_ocr(
            config,
            image_path=image_path,
            checkpoint_path=checkpoint_path,
            output_dir=tmp_path / "out",
            show_progress=False,
        )


def test_page_image_ocr_reports_missing_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = prepare_test_config(tmp_path)
    image_path = create_document_like_image(tmp_path / "page.png")

    def fake_extract(config, source, output_dir, params):
        lines_dir = Path(output_dir)
        lines_dir.mkdir(parents=True, exist_ok=True)
        line_image = lines_dir / "line_0001.png"
        line_image.write_bytes(b"fake")
        manifest_path = lines_dir / "line_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "source_image": str(source),
                    "line_count": 1,
                    "lines": [
                        {
                            "line_id": "line_0001",
                            "image_path": str(line_image),
                            "bbox": [0, 0, 20, 10],
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        preview_path = lines_dir / "lines_preview.png"
        preview_path.write_bytes(b"preview")
        return SimpleNamespace(
            source_image_path=Path(source).resolve(),
            lines_dir=lines_dir,
            manifest_path=manifest_path,
            preview_path=preview_path,
            line_count=1,
        )

    monkeypatch.setattr("docmanage.page_image_ocr.extract_page_lines", fake_extract)

    with pytest.raises(PageImageOcrError, match="Не нашел checkpoint"):
        run_page_image_ocr(
            config,
            image_path=image_path,
            checkpoint_path=tmp_path / "missing.pt",
            output_dir=tmp_path / "out",
            show_progress=False,
        )


def prepare_test_config(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "project_name: docmanage-test",
                "run_mode: test",
                "data_dir: data",
                "artifacts_dir: artifacts",
                "temp_dir: tmp",
                "log_level: INFO",
            ]
        ),
        encoding="utf-8",
    )

    config = load_config(config_path)
    prepare_directories(config)
    return config
