#!/usr/bin/env python3
import argparse, joblib
import pandas as pd
from src.features import add_engineered_features

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CSV with same columns except 'failure'")
    ap.add_argument("--model", required=True)
    ap.add_argument("--pred_out", required=True)
    args = ap.parse_args()

    pipe = joblib.load(args.model)
    df = pd.read_csv(args.data)
    df_feat = add_engineered_features(df)
    prob = pipe.predict_proba(df_feat)[:,1]
    out = df.copy()
    out["failure_prob"] = prob
    out.to_csv(args.pred_out, index=False)
    print(f"Wrote predictions to {args.pred_out}")

if __name__ == "__main__":
    main()
