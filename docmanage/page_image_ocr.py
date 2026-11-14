from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from .config import AppConfig
from .line_extraction import (
    LineExtractionError,
    LineExtractionParams,
    extract_page_lines,
    resolve_page_image_path,
)
from .page_ocr import PageOcrError, run_page_ocr_from_manifest


class PageImageOcrError(ValueError):
    pass


@dataclass(slots=True, frozen=True)
class PageImageOcrResult:
    source_image_path: Path
    checkpoint_path: Path
    output_dir: Path
    lines_dir: Path
    line_manifest_path: Path
    preview_path: Path
    page_text_json_path: Path
    page_text_txt_path: Path
    run_manifest_path: Path
    line_count: int
    recognized_line_count: int
    failed_line_count: int


def run_page_image_ocr(
    config: AppConfig,
    image_path: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path | None = None,
    line_params: LineExtractionParams | None = None,
    device_name: str = "cpu",
    show_progress: bool = True,
) -> PageImageOcrResult:
    try:
        actual_image_path = resolve_page_image_path(image_path)
    except LineExtractionError as error:
        raise PageImageOcrError(str(error)) from error

    actual_output_dir = resolve_page_output_dir(config, actual_image_path, output_dir)
    lines_dir = actual_output_dir / "lines"

    try:
        # Сначала сохраняем строки и line_manifest.
        line_result = extract_page_lines(
            config,
            source=actual_image_path,
            output_dir=lines_dir,
            params=line_params,
        )
    except LineExtractionError as error:
        if str(error) == "Строки не найдены":
            raise PageImageOcrError("Строки не найдены. OCR не запускался.") from error
        raise PageImageOcrError(str(error)) from error

    try:
        # Затем передаем line_manifest в уже готовый OCR по строкам.
        page_result = run_page_ocr_from_manifest(
            manifest_path=line_result.manifest_path,
            checkpoint_path=checkpoint_path,
            output_dir=actual_output_dir,
            device_name=device_name,
            show_progress=show_progress,
        )
    except PageOcrError as error:
        raise PageImageOcrError(str(error)) from error

    run_manifest_path = actual_output_dir / "run_manifest.json"
    result = PageImageOcrResult(
        source_image_path=actual_image_path,
        checkpoint_path=page_result.checkpoint_path,
        output_dir=actual_output_dir,
        lines_dir=line_result.lines_dir,
        line_manifest_path=line_result.manifest_path,
        preview_path=line_result.preview_path,
        page_text_json_path=page_result.json_path,
        page_text_txt_path=page_result.text_path,
        run_manifest_path=run_manifest_path,
        line_count=line_result.line_count,
        recognized_line_count=page_result.recognized_line_count,
        failed_line_count=page_result.failed_line_count,
    )
    save_run_manifest(result)
    return result


def resolve_page_output_dir(
    config: AppConfig,
    image_path: Path,
    output_dir: str | Path | None,
) -> Path:
    if output_dir is None:
        path = config.artifacts_dir / "pages" / build_page_run_id(image_path)
    else:
        path = Path(output_dir).expanduser().resolve()

    if path.exists() and not path.is_dir():
        raise PageImageOcrError("Папка результата указывает на файл")

    try:
        # Не смешиваем новые строки и текст с результатом предыдущего запуска.
        if path.exists() and any(path.iterdir()):
            raise PageImageOcrError("Папка результата не пустая. Укажите новую папку.")
        path.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise PageImageOcrError("Не удалось создать папку результата") from error

    return path


def build_page_run_id(image_path: Path) -> str:
    try:
        checksum = sha256()
        with image_path.open("rb") as image_file:
            for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
                checksum.update(chunk)
        digest = checksum.hexdigest()
    except OSError as error:
        raise PageImageOcrError("Не удалось прочитать страницу") from error

    return f"page_{digest[:12]}"


def save_run_manifest(result: PageImageOcrResult) -> None:
    payload = {
        "source_image": str(result.source_image_path),
        "checkpoint_path": str(result.checkpoint_path),
        "output_dir": str(result.output_dir),
        "lines_dir": str(result.lines_dir),
        "line_manifest_path": str(result.line_manifest_path),
        "preview_path": str(result.preview_path),
        "page_text_json_path": str(result.page_text_json_path),
        "page_text_txt_path": str(result.page_text_txt_path),
        "line_count": result.line_count,
        "recognized_line_count": result.recognized_line_count,
        "failed_line_count": result.failed_line_count,
        "created_at": current_timestamp(),
    }

    try:
        result.run_manifest_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as error:
        raise PageImageOcrError("Не удалось сохранить run_manifest") from error


def current_timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )
