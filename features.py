import pandas as pd
import numpy as np

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Simple physics-adjacent proxies
    df["temp_diff_C"] = df["die_temp_C"] - df["cavity_temp_C"]
    df["heat_flux_proxy"] = df["cooling_rate_C_s"] * df["thickness_mm"]
    df["stress_proxy"] = df["forging_force_kN"] / (df["thickness_mm"] + 1e-3)
    # Normalize units / guards
    df["fillet_radius_mm"] = df["fillet_radius_mm"].clip(lower=0.1)
    return df
