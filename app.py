"""Streamlit DICOM body-part identifier using metadata and MedGemma."""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from config import (
    DEFAULT_CT_WINDOW_LEVEL,
    DEFAULT_CT_WINDOW_WIDTH,
)
from dicom_utils import choose_best_series, collect_dicom_files, group_by_series, load_series, safe_extract_zip
from medgemma_inference import run_medgemma
from metadata_utils import extract_metadata_body_labels, extract_modality, get_safe_series_metadata
from sample_registry import body_part_folder_options, scan_limited_sample_series
from series_rendering import render_adaptive_series_montages
from ui_components import render_label_pills, render_model_outputs_table, render_safe_metadata, render_warnings
from viewer import render_dicom_viewer, render_empty_viewer


st.set_page_config(layout="wide", page_title="DICOM Body-Part Identifier v4")


def init_state() -> None:
    defaults = {
        "loaded_series_data": None,
        "fusion_result": None,
        "safe_metadata": {},
        "medgemma_result": {},
        "warnings": [],
        "uploaded_tempdir": None,
        "show_debug_metadata": False,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def load_uploaded_zip(uploaded_file) -> tuple[dict, list[str]]:
    warnings = []
    if st.session_state.uploaded_tempdir is not None:
        st.session_state.uploaded_tempdir.cleanup()
    tempdir = tempfile.TemporaryDirectory()
    st.session_state.uploaded_tempdir = tempdir
    root = safe_extract_zip(uploaded_file, Path(tempdir.name))
    paths = collect_dicom_files(root)
    series_map = group_by_series(paths)
    if not series_map:
        raise ValueError("No valid DICOM image series found in ZIP.")
    if len(series_map) > 1:
        warnings.append(f"ZIP contained {len(series_map)} image series; selected the largest by file count.")
    uid = choose_best_series(series_map)
    return load_series(series_map[uid]), warnings


def load_sample(sample: dict) -> dict:
    return load_series([Path(path) for path in sample["paths"]])


def dedupe_labels(labels: list[str]) -> list[str]:
    cleaned = []
    for label in labels:
        if not label or label in cleaned:
            continue
        cleaned.append(label)
    if len(cleaned) > 1 and "unknown" in cleaned:
        cleaned.remove("unknown")
    return cleaned or ["unknown"]


def apply_label_consistency_rules(labels: list[str], metadata_labels: list[str]) -> tuple[list[str], list[str]]:
    warnings = []
    cleaned = dedupe_labels(labels)
    metadata_set = set(metadata_labels) - {"unknown"}
    output_set = set(cleaned) - {"unknown"}

    torso_labels = {"chest_lung", "abdomen", "pelvis"}
    neuro_labels = {"brain", "head_neck"}
    torso_context = bool((metadata_set | output_set) & torso_labels)
    neuro_output = output_set & neuro_labels
    whole_body_present = "whole_body" in output_set

    if torso_context and neuro_output and not whole_body_present:
        cleaned = [label for label in cleaned if label not in neuro_labels]
        warnings.append("Removed brain/head_neck from a non-whole-body torso label set.")

    if cleaned == ["unknown"] and metadata_set:
        cleaned = [label for label in metadata_labels if label != "unknown"]
        warnings.append("MedGemma returned unknown; using metadata-derived body label as a fallback.")

    return dedupe_labels(cleaned), warnings


def analyze(series_data: dict) -> None:
    warnings = list(series_data.get("warnings", []))
    safe_metadata = get_safe_series_metadata(series_data)
    modality = extract_modality(safe_metadata)
    metadata_labels = extract_metadata_body_labels(safe_metadata)
    montages, selected_indices = render_adaptive_series_montages(
        series_data,
        max_slices=64,
        max_tiles_per_montage=64,
        window_level=DEFAULT_CT_WINDOW_LEVEL,
        window_width=DEFAULT_CT_WINDOW_WIDTH,
    )
    warnings.append(
        f"AI reviewed {len(selected_indices)} adaptive slices from {series_data['volume'].shape[0]} total slices "
        f"across {len(montages)} montage page(s)."
    )

    page_results = []
    all_labels = []
    for montage in montages:
        result = run_medgemma(montage, modality, safe_metadata)
        page_results.append(result)
        if result.get("warning"):
            warnings.append(result["warning"])
        all_labels.extend(result.get("visible_body_regions", []))
    model_labels, consistency_warnings = apply_label_consistency_rules(all_labels, metadata_labels)
    warnings.extend(consistency_warnings)
    medgemma_result = {
        "visible_body_regions": model_labels,
        "metadata_hint_labels": metadata_labels,
        "page_results": page_results,
        "model": "MedGemma",
    }

    label_result = {
        "modality": modality,
        "selected_model": "MedGemma",
        "model_labels": model_labels,
    }

    st.session_state.loaded_series_data = series_data
    st.session_state.fusion_result = label_result
    st.session_state.safe_metadata = safe_metadata
    st.session_state.medgemma_result = medgemma_result
    st.session_state.warnings = warnings


def render_left_column() -> None:
    st.header("Image Selection")
    source = st.radio("Input source", ["Upload ZIP", "Sample series"])
    selected_sample = None
    uploaded_file = None

    if source == "Upload ZIP":
        uploaded_file = st.file_uploader(
            "Upload DICOM ZIP",
            type=["zip"],
            help="Upload a ZIP containing one DICOM series or a DICOM study folder.",
        )
    else:
        body_parts = body_part_folder_options()
        if not body_parts:
            st.warning("No local body-part folders found under data/.")
        else:
            selected_body_part = st.selectbox("Body part folder", body_parts)

            with st.spinner("Finding up to 15 matching sample series..."):
                filtered_samples = scan_limited_sample_series(selected_body_part, max_series=15)
            if not filtered_samples:
                st.warning("No matching DICOM series found for that body part folder.")
                return
            labels = [
                f"{sample['display']} ({sample['n_files']} files)"
                for sample in filtered_samples
            ]
            selected_label = st.selectbox("Series", labels)
            selected_sample = filtered_samples[labels.index(selected_label)]

    st.session_state.show_debug_metadata = False
    if st.button("Analyze", type="primary"):
        try:
            input_warnings = []
            if source == "Upload ZIP":
                if uploaded_file is None:
                    st.warning("Upload a DICOM ZIP before analyzing.")
                    return
                series_data, input_warnings = load_uploaded_zip(uploaded_file)
            else:
                if selected_sample is None:
                    st.warning("Select a sample series before analyzing.")
                    return
                series_data = load_sample(selected_sample)
            analyze(
                series_data,
            )
            st.session_state.warnings = input_warnings + st.session_state.warnings
        except Exception as exc:
            st.error(str(exc))


def render_right_column() -> None:
    st.caption("Research prototype. Not for clinical use.")
    render_label_pills(st.session_state.fusion_result)
    series_data = st.session_state.loaded_series_data
    if series_data is None:
        render_empty_viewer()
        return
    render_dicom_viewer(series_data)
    render_model_outputs_table(st.session_state.medgemma_result)
    render_safe_metadata(st.session_state.safe_metadata, st.session_state.show_debug_metadata)
    render_warnings(st.session_state.warnings)


def main() -> None:
    init_state()
    st.title("DICOM Body-Part Identifier v4")
    left_col, right_col = st.columns([1, 3])
    with left_col:
        render_left_column()
    with right_col:
        render_right_column()


if __name__ == "__main__":
    main()
