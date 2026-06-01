"""BiomedCLIP zero-shot body-region inference."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from config import BIOMEDCLIP_MODEL_NAME, LOCAL_BIOMEDCLIP_PATH, SUPPORTED_BODY_LABELS, get_device


POSITIVE_PROMPTS = {
    "brain": ["this full dicom series montage shows the brain", "visible anatomy includes brain"],
    "head_neck": ["this full dicom series montage shows the head and neck", "visible anatomy includes neck"],
    "chest_lung": ["this full dicom series montage shows the chest and lungs", "visible anatomy includes lungs", "visible anatomy includes chest"],
    "breast": ["this full dicom series montage shows the breast", "visible anatomy includes breast"],
    "abdomen": ["this full dicom series montage shows the abdomen", "visible anatomy includes abdominal organs"],
    "liver": ["visible anatomy includes liver", "this medical image montage shows the liver"],
    "pancreas": ["visible anatomy includes pancreas", "this medical image montage shows the pancreas"],
    "kidney": ["visible anatomy includes kidneys", "this medical image montage shows the kidneys"],
    "pelvis": ["this full dicom series montage shows the pelvis", "visible anatomy includes pelvis"],
    "prostate": ["visible anatomy includes prostate", "this medical image montage shows the prostate"],
    "spine": ["this full dicom series montage shows the spine", "visible anatomy includes spine"],
    "upper_extremity": ["visible anatomy includes upper extremity", "visible anatomy includes arm shoulder wrist or hand"],
    "lower_extremity": ["visible anatomy includes lower extremity", "visible anatomy includes hip leg knee ankle or foot"],
    "musculoskeletal": ["this is a musculoskeletal radiology series", "visible anatomy includes bones and joints"],
    "whole_body": ["this is a whole body medical scan", "visible anatomy spans skull to thigh or whole body"],
    "bone": ["visible anatomy includes bones", "this is a nuclear medicine bone scan"],
    "cardiac": ["visible anatomy includes the heart", "this is a cardiac medical image"],
    "thyroid": ["visible anatomy includes thyroid", "this medical image montage shows the thyroid"],
    "vascular": ["visible anatomy includes blood vessels", "this is a vascular angiography image"],
}

NEGATIVE_PROMPTS = {
    "brain": ["this full dicom series montage does not show the brain"],
    "head_neck": ["this full dicom series montage does not show the head or neck"],
    "chest_lung": ["this full dicom series montage does not show the chest or lungs"],
    "breast": ["this full dicom series montage does not show breast anatomy"],
    "abdomen": ["this full dicom series montage does not show the abdomen"],
    "liver": ["this full dicom series montage does not show the liver"],
    "pancreas": ["this full dicom series montage does not show the pancreas"],
    "kidney": ["this full dicom series montage does not show the kidneys"],
    "pelvis": ["this full dicom series montage does not show the pelvis"],
    "prostate": ["this full dicom series montage does not show the prostate"],
    "spine": ["this full dicom series montage does not show the spine"],
    "upper_extremity": ["this full dicom series montage does not show the upper extremities"],
    "lower_extremity": ["this full dicom series montage does not show the lower extremities"],
    "musculoskeletal": ["this full dicom series montage does not show musculoskeletal anatomy"],
    "whole_body": ["this full dicom series montage is not a whole body scan"],
    "bone": ["this full dicom series montage does not show bones"],
    "cardiac": ["this full dicom series montage does not show the heart"],
    "thyroid": ["this full dicom series montage does not show the thyroid"],
    "vascular": ["this full dicom series montage does not show blood vessels"],
}


@st.cache_resource(show_spinner=False)
def load_biomedclip_model():
    import open_clip
    import open_clip.factory as open_clip_factory

    device = get_device()
    if LOCAL_BIOMEDCLIP_PATH.exists():
        config_path = LOCAL_BIOMEDCLIP_PATH / "open_clip_config.json"
        weights_path = LOCAL_BIOMEDCLIP_PATH / "open_clip_pytorch_model.bin"
        if not config_path.exists() or not weights_path.exists():
            raise FileNotFoundError(f"BiomedCLIP local files are incomplete under {LOCAL_BIOMEDCLIP_PATH}")

        with config_path.open("r") as f:
            model_cfg = json.load(f)["model_cfg"]

        # The downloaded repo stores OpenCLIP config separately. Register a local
        # architecture and point the text model/tokenizer at the local folder.
        model_cfg["text_cfg"]["hf_model_name"] = str(LOCAL_BIOMEDCLIP_PATH)
        model_cfg["text_cfg"]["hf_tokenizer_name"] = str(LOCAL_BIOMEDCLIP_PATH)
        registered_config = Path(tempfile.gettempdir()) / "biomedclip_local_open_clip.json"
        registered_config.write_text(json.dumps(model_cfg))
        model_name = registered_config.stem
        open_clip_factory.add_model_config(registered_config)

        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=str(weights_path),
            device=device,
        )
        tokenizer = open_clip.get_tokenizer(model_name)
    else:
        model_name = f"hf-hub:{BIOMEDCLIP_MODEL_NAME}"
        model, preprocess = open_clip.create_model_from_pretrained(model_name, device=device)
        tokenizer = open_clip.get_tokenizer(model_name)
    model.to(device).eval()
    return model, preprocess, tokenizer, device


def build_biomedclip_prompts(modality: str) -> dict[str, list[str]]:
    prompts = {label: list(values) for label, values in POSITIVE_PROMPTS.items()}
    if modality == "CT":
        prompts["chest_lung"].append("a chest CT scan")
        prompts["abdomen"].append("an abdominal CT scan")
    elif modality in {"CR", "DX"}:
        prompts["chest_lung"].append("a frontal chest radiograph")
    return prompts


def run_biomedclip(montage_image: Image.Image, modality: str, threshold: float) -> dict:
    model, preprocess, tokenizer, device = load_biomedclip_model()
    prompts_by_label = build_biomedclip_prompts(modality)
    labels = [label for label in SUPPORTED_BODY_LABELS if label != "unknown"]
    texts = []
    spans: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {}
    for label in labels:
        positive_start = len(texts)
        texts.extend(prompts_by_label[label])
        positive_span = (positive_start, len(texts))
        negative_start = len(texts)
        texts.extend(NEGATIVE_PROMPTS[label])
        negative_span = (negative_start, len(texts))
        spans[label] = (positive_span, negative_span)

    image = preprocess(montage_image).unsqueeze(0).to(device)
    text_tokens = tokenizer(texts).to(device)
    with torch.no_grad():
        image_features = model.encode_image(image)
        text_features = model.encode_text(text_tokens)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        prompt_scores = (100.0 * image_features @ text_features.T).squeeze(0).detach().cpu().numpy()

    scores = {}
    for label, ((pos_start, pos_end), (neg_start, neg_end)) in spans.items():
        pos_score = float(np.max(prompt_scores[pos_start:pos_end]))
        neg_score = float(np.max(prompt_scores[neg_start:neg_end]))
        pair = np.asarray([neg_score, pos_score], dtype=np.float32)
        pair_exp = np.exp(pair - np.max(pair))
        pair_probs = pair_exp / max(float(pair_exp.sum()), 1e-8)
        scores[label] = float(pair_probs[1])

    top_labels = sorted(
        [{"label": label, "probability": score} for label, score in scores.items()],
        key=lambda item: item["probability"],
        reverse=True,
    )
    positives = [item["label"] for item in top_labels if item["probability"] >= threshold]
    if not positives:
        # BiomedCLIP is contrastive, not generative: always expose its strongest
        # body-part label rather than returning an empty list after calibration drift.
        positives = [top_labels[0]["label"]] if top_labels else ["unknown"]
    if "whole_body" in positives:
        positives = list(dict.fromkeys(positives + ["chest_lung", "abdomen", "pelvis"]))
    return {
        "positive_labels": positives,
        "visible_body_regions": positives,
        "scores": scores,
        "top_labels": top_labels[:10],
        "model": "BiomedCLIP",
    }
