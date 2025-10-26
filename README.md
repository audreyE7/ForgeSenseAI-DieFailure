# ForgeSense AI — Die Failure Prediction

Predict die failure using **geometric, thermal, and process** features.
This repo provides a clean, reproducible pipeline: feature engineering, training, evaluation,
and simple inference from CSV. It mirrors the resume bullet:
> Trained ML models predicting die failure from geometric + thermal data; benchmarked against physics-based estimates.

## Features
- **Data**: geometry (radii, thickness), thermal (die/cavity temp, cooling rate), process (force, lube, material)
- **Pipeline**: `ColumnTransformer` + scaling/one-hot + `RandomForestClassifier`
- **Evaluation**: ROC-AUC, PR-AUC, confusion matrix, calibration curve
- **CLI**: `scripts/train.py`, `scripts/evaluate.py`, `scripts/infer.py`
- **Repro**: deterministic seeds, requirements.txt

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate   # windows: .venv\Scripts\activate
pip install -r requirements.txt

# Train
python scripts/train.py --data data/sample_forge.csv --model_out models/rf.joblib

# Evaluate
python scripts/evaluate.py --data data/sample_forge.csv --model models/rf.joblib --report_out docs/report.txt

# Inference on new CSV
python scripts/infer.py --data data/sample_new.csv --model models/rf.joblib --pred_out docs/predictions.csv
```

## Files
- `src/data.py` — load & split; schema checks
- `src/features.py` — basic feature engineering
- `src/model.py` — sklearn pipeline
- `scripts/train.py` / `scripts/evaluate.py` / `scripts/infer.py`
- `data/sample_forge.csv` — synthetic small dataset for demo
- `data/sample_new.csv` — demo inference rows

## Roadmap
- Add physics-informed features (thermal fatigue damage, Coffin–Manson proxies)
- Add time-to-failure regression head
- Compare with COMSOL/Thermal Desktop-derived temperature fields

