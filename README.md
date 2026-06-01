# Prototype V4: Foundation Models

This folder collects resources for evaluating biomedical foundation models:

- **BiomedCLIP**: biomedical image-text encoder from Microsoft.
- **MedGemma**: Google's medical text/image model family.

This is a research prototype and is not for clinical use.

## Install

```bash
cd prototype_v4_foundation_models
pip install -r requirements-v4.txt
```

## Model Sources

Model metadata is stored in:

```text
resources/model_sources.json
```

Current model IDs:

```text
microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224
google/medgemma-4b-it
google/medgemma-4b-pt
```

BiomedCLIP is public on Hugging Face. MedGemma requires accepting Google's
Health AI terms on Hugging Face and authenticating locally.

## Download

Dry-run access check:

```bash
python download_resources.py --model all --dry_run
```

Download BiomedCLIP:

```bash
python download_resources.py --model biomedclip
```

Download MedGemma after accepting terms and authenticating:

```bash
huggingface-cli login
python download_resources.py --model medgemma_4b_it
```

Or use an environment token:

```bash
export HF_TOKEN="your_huggingface_token"
python download_resources.py --model medgemma_4b_it
```

Downloaded files are placed under:

```text
model_cache/
```

## Check BiomedCLIP

```bash
python check_biomedclip.py
```

## Notes

MedGemma model files can be large and may not fit comfortably on all laptops.
The downloader intentionally skips gated models unless access is available.

