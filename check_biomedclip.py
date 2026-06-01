"""Minimal BiomedCLIP load check after resources are downloaded."""

from __future__ import annotations

from pathlib import Path

import open_clip
import torch


ROOT = Path(__file__).resolve().parent
LOCAL_BIOMEDCLIP = ROOT / "model_cache" / "biomedclip"


def main() -> None:
    model_name = (
        str(LOCAL_BIOMEDCLIP)
        if LOCAL_BIOMEDCLIP.exists()
        else "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    )
    model, _, preprocess = open_clip.create_model_and_transforms(model_name)
    model.eval()
    print(f"Loaded BiomedCLIP from: {model_name}")
    print(f"Device available: {'cuda' if torch.cuda.is_available() else 'cpu/mps'}")
    print(f"Preprocess: {preprocess}")


if __name__ == "__main__":
    main()

