"""Configuration constants for the v4 Streamlit prototype."""

from __future__ import annotations

from pathlib import Path

import torch


APP_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = APP_ROOT.parent

BIOMEDCLIP_MODEL_NAME = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
MEDGEMMA_MODEL_NAME = "google/medgemma-1.5-4b-it"
FALLBACK_MEDGEMMA_MODEL_NAME = "google/medgemma-4b-it"

LOCAL_BIOMEDCLIP_PATH = (
    APP_ROOT / "models_cache" / "biomedclip"
    if (APP_ROOT / "models_cache" / "biomedclip").exists()
    else APP_ROOT / "model_cache" / "biomedclip"
)
LOCAL_MEDGEMMA_4B_IT_PATH = (
    APP_ROOT / "models_cache" / "medgemma_4b_it"
    if (APP_ROOT / "models_cache" / "medgemma_4b_it").exists()
    else APP_ROOT / "model_cache" / "medgemma_4b_it"
)

DEFAULT_NUM_SLICES = 25
DEFAULT_IMAGE_SIZE = 224
FULL_SERIES_MONTAGE_TILE_SIZE = 96
DEFAULT_BIOMEDCLIP_THRESHOLD = 0.25
DEFAULT_CT_WINDOW_LEVEL = 40
DEFAULT_CT_WINDOW_WIDTH = 400

SUPPORTED_BODY_LABELS = [
    "brain",
    "head_neck",
    "chest_lung",
    "breast",
    "abdomen",
    "liver",
    "pancreas",
    "kidney",
    "pelvis",
    "prostate",
    "spine",
    "upper_extremity",
    "lower_extremity",
    "musculoskeletal",
    "whole_body",
    "bone",
    "cardiac",
    "thyroid",
    "vascular",
    "unknown",
]

SAFE_METADATA_FIELDS = [
    "Modality",
    "BodyPartExamined",
    "SeriesDescription",
    "StudyDescription",
    "ProtocolName",
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "Rows",
    "Columns",
]

PHI_FIELDS_TO_EXCLUDE = {
    "PatientName",
    "PatientBirthDate",
    "AccessionNumber",
    "InstitutionName",
    "ReferringPhysicianName",
}


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
