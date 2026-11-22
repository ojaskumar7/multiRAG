from pathlib import Path

from src.config import EXCLUDED_FILES
from src.data_loader import _exclude_files


def test_exclude_files_removes_resolved_paths(tmp_path):
    keep = tmp_path / "keep.pdf"
    skip = tmp_path / "skip.pdf"
    keep.write_text("keep")
    skip.write_text("skip")

    assert _exclude_files([keep, skip], {skip.resolve()}) == [keep]


def test_weather_spreadsheet_is_excluded_by_default():
    assert any(Path(path).name == "weatherHistory.xlsx" for path in EXCLUDED_FILES)
