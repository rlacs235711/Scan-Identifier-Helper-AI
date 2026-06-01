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
This folder is intentionally local and may not be synced with GitHub because
DICOM datasets often contain too many large files.

To use the sample dropdown, create the folder and stock it with DICOM files:

```bash
mkdir -p sample_data
```

Recommended layout:

```text
sample_data/
  CT_CHEST/
    <series or study folders containing DICOM files>
  CT_ABDOMEN_PELVIS/
    <series or study folders containing DICOM files>
  MR_BRAIN/
    <series or study folders containing DICOM files>
```

The first dropdown is populated from the top-level folders inside
`sample_data/`. After you choose one, the app scans that folder for up to 15
valid DICOM series.

## Uploads

Upload mode accepts a ZIP containing a DICOM series or DICOM study folder. ZIP
paths are validated to prevent path traversal, and uploaded files are extracted
only to temporary session storage.

Direct standalone `.dcm` uploads are not supported in this version; place one or
more DICOM files/folders inside a ZIP before uploading.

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
