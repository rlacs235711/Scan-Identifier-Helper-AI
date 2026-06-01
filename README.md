# Prototype V4: MedGemma DICOM Body-Part Identifier

Streamlit DICOM viewer using metadata and MedGemma for body-part identification
from rendered DICOM montages.

This is a local research prototype and is not for clinical use.

## Install

```bash
cd prototype_v4_foundation_models
pip install -r requirements-v4.txt
```

## Run

```bash
streamlit run app.py
```

The left panel intentionally stays simple:

- choose upload or sample series
- click `Analyze`

The app uses adaptive slice selection to build montage pages from representative
DICOM slices. MedGemma reviews those montage images and returns body-part labels.

## Model

MedGemma uses Hugging Face Transformers. The app first looks for `models_cache/`,
then falls back to `model_cache/`:

```text
models_cache/medgemma_4b_it/
model_cache/medgemma_4b_it/
```

Some MedGemma models require accepting model terms on Hugging Face and logging
in with:

```bash
hf auth login
```

Inference runs locally on your laptop after the model files are available.

## Sample Data

Put sample DICOM series under:

```text
sample_data/
```

The app scans only the v4-local `sample_data/` folder for dropdown samples.

## Uploads

Upload mode accepts a ZIP containing a DICOM series or DICOM study folder. ZIP
paths are validated to prevent path traversal, and uploaded files are extracted
only to temporary session storage.

The local Streamlit config sets upload size to 1 GB:

```text
.streamlit/config.toml
```

## Privacy

PHI-bearing fields such as `PatientName`, `PatientBirthDate`, `AccessionNumber`,
`InstitutionName`, and `ReferringPhysicianName` are not displayed. `PatientID`,
when present, is hashed before use in metadata utilities.

## Troubleshooting

- Pixel decoding errors usually mean `pylibjpeg[all]` or `python-gdcm` is missing.
- MedGemma failures may be due to gated model access, insufficient RAM, or device
  support. The DICOM viewer still works if MedGemma fails.
- Metadata and AI conflicts are expected sometimes. Metadata can be wrong or
  incomplete, and AI outputs should be manually reviewed.
