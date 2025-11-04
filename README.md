# Local ML Model: Predict Heart Rate, SpO₂, Glucose

This project trains a model on vitals and lifestyle factors to predict:
- Heart Rate (bpm)
- SpO₂ (% oxygen saturation)
- Glucose (mg/dL)

It exposes a local FastAPI server with a simple web page for predictions.

## Data Sources

- Kaggle: Human Vital Sign Dataset (`human-vital-sign-dataset`) — place CSV under `data/kaggle_vitals.csv`.
  - Dataset page: `https://www.kaggle.com/datasets/nasirayub2/human-vital-sign-dataset`
- MIMIC-IV v3.1 (optional; requires credentialed access) — export relevant tables to CSV and place under `data/mimic_vitals.csv`.
  - Reference: [MIMIC-IV v3.1 on PhysioNet](https://physionet.org/content/mimiciv/3.1/)

If MIMIC data is not available, the training uses Kaggle data only.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Prepare Data

Create a `data/` directory and add files:
- `data/kaggle_vitals.csv` — Kaggle CSV extracted.
- `data/mimic_vitals.csv` — optional CSV exported from MIMIC-IV.

You can adjust paths via environment variables (see below).

## Train

```bash
python train/train.py
```
Artifacts are saved to `artifacts/`:
- `model.joblib` — multi-output regressor
- `preprocessor.joblib` — encoders and feature order

## Run API (localhost)

```bash
uvicorn app.main:app --reload --port 8000
```
Open the test page:
- `http://localhost:8000` (serves `static/index.html`)

## Environment Variables (optional)

- `KAGGLE_DATA_PATH` (default: `data/kaggle_vitals.csv`)
- `MIMIC_DATA_PATH` (default: `data/mimic_vitals.csv`)
- `ARTIFACTS_DIR` (default: `artifacts`)

## Citations

- MIMIC-IV: Johnson, A., Bulgarelli, L., Pollard, T., et al. (2024). MIMIC-IV (version 3.1). PhysioNet. `https://doi.org/10.13026/kpb9-mt58`. See project page: [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/).

## Notes

- Do not commit `data/` or `artifacts/` to version control.
- This code expects deidentified/authorized data use per respective licenses.



