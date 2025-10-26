#!/usr/bin/env python3
import argparse, joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, precision_recall_curve
from src.data import load_dataset, NUMERIC_COLS, CATEGORICAL_COLS, TARGET_COL
from src.features import add_engineered_features

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--report_out", required=True)
    args = ap.parse_args()

    df = add_engineered_features(load_dataset(args.data))
    pipe = joblib.load(args.model)

    y_true = df[TARGET_COL].values
    X = df.drop(columns=[TARGET_COL])
    y_prob = pipe.predict_proba(X)[:,1]
    y_pred = (y_prob >= 0.5).astype(int)

    roc = roc_auc_score(y_true, y_prob)
    ap_score = average_precision_score(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred)

    # Save a small text report
    with open(args.report_out, "w") as f:
        f.write(f"ROC-AUC: {roc:.3f}\n")
        f.write(f"PR-AUC: {ap_score:.3f}\n")
        f.write(f"Confusion Matrix:\n{cm}\n")

    print(f"Saved report -> {args.report_out}")

if __name__ == "__main__":
    main()
