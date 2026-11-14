from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_project_state_exists_and_mentions_stage_14() -> None:
    state_path = PROJECT_ROOT / "PROJECT_STATE.md"
    assert state_path.exists()

    text = state_path.read_text(encoding="utf-8")
    assert "Этап 14" in text
    assert "ocr-page-image" in text
