#!/usr/bin/env python3
import argparse, joblib
from sklearn.metrics import roc_auc_score
from src.data import load_dataset, train_test_split_df, NUMERIC_COLS, CATEGORICAL_COLS, TARGET_COL
from src.features import add_engineered_features
from src.model import make_pipeline

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model_out", required=True)
    args = ap.parse_args()

    df = load_dataset(args.data)
    df = add_engineered_features(df)
    tr, te = train_test_split_df(df, test_size=0.2, seed=42)

    pipe = make_pipeline(NUMERIC_COLS + ["temp_diff_C","heat_flux_proxy","stress_proxy"], CATEGORICAL_COLS)
    pipe.fit(tr.drop(columns=[TARGET_COL]), tr[TARGET_COL])

    # quick metric
    prob = pipe.predict_proba(te.drop(columns=[TARGET_COL]))[:,1]
    auc = roc_auc_score(te[TARGET_COL], prob)
    print(f"ROC-AUC (holdout): {auc:.3f}")

    joblib.dump(pipe, args.model_out)
    print(f"Saved model to {args.model_out}")

if __name__ == "__main__":
    main()
