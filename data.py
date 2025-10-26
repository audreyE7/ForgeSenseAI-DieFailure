import pandas as pd
from typing import Tuple

NUMERIC_COLS = [
    "thickness_mm","fillet_radius_mm","die_temp_C","cavity_temp_C",
    "cooling_rate_C_s","forging_force_kN","preheat_time_s"
]
CATEGORICAL_COLS = ["material","lubricant"]
TARGET_COL = "failure"

def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(NUMERIC_COLS + CATEGORICAL_COLS + [TARGET_COL]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df

def train_test_split_df(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> Tuple[pd.DataFrame,pd.DataFrame]:
    # simple split by index for determinism
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n_test = int(len(df) * test_size)
    return df.iloc[:-n_test].copy(), df.iloc[-n_test:].copy()
