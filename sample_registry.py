"""Fast local sample DICOM series discovery."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from dicom_utils import is_dicom_file, read_metadata
from metadata_utils import extract_modality


APP_ROOT = Path(__file__).resolve().parent
DATA_ROOT = APP_ROOT / "sample_data"


@st.cache_data(show_spinner=False)
def body_part_folder_options(data_root: str | None = None) -> list[str]:
    root = Path(data_root) if data_root else DATA_ROOT
    if not root.exists():
        return []
    return sorted(path.name for path in root.iterdir() if path.is_dir())


@st.cache_data(show_spinner=False)
def scan_limited_sample_series(
    body_part_folder: str,
    max_series: int = 15,
    data_root: str | None = None,
) -> list[dict]:
    root = Path(data_root) if data_root else DATA_ROOT
    search_root = root / body_part_folder
    if not search_root.exists():
        return []

    series_paths: dict[str, list[Path]] = {}
    metadata_by_uid: dict[str, dict] = {}
    for path in search_root.rglob("*"):
        if not path.is_file() or not is_dicom_file(path):
            continue
        try:
            metadata = read_metadata(path)
        except Exception:
            continue
        uid = metadata.get("SeriesInstanceUID")
        if not uid:
            continue
        series_paths.setdefault(uid, []).append(path)
        metadata_by_uid.setdefault(uid, metadata)
        if len(series_paths) >= max_series:
            break

    samples = []
    for uid, paths in series_paths.items():
        metadata = metadata_by_uid.get(uid, {})
        folder_name = paths[0].parent.name
        modality = extract_modality(metadata)
        display = f"{body_part_folder} / {folder_name}"
        samples.append(
            {
                "display": display,
                "series_uid": uid,
                "body_part": body_part_folder,
                "modality": modality,
                "paths": [str(path) for path in paths],
                "n_files": len(paths),
            }
        )
    return sorted(samples, key=lambda item: item["display"])


def discover_sample_series(max_series_per_root: int = 200) -> list[dict]:
    """Compatibility wrapper for older app imports."""
    samples = []
    for folder in body_part_folder_options():
        for sample in scan_limited_sample_series(folder, max_series=max_series_per_root):
            samples.append(
                {
                    "display_name": sample["display"],
                    "series_uid": sample["series_uid"],
                    "series_paths": sample["paths"],
                    "category": sample["body_part"],
                    "series_description": sample["display"],
                    "modality": sample["modality"],
                }
            )
    return samples
