from typing import List
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

def make_pipeline(numeric_cols: List[str], categorical_cols: List[str]) -> Pipeline:
    numeric = Pipeline(steps=[("scaler", StandardScaler(with_mean=False))])
    categorical = Pipeline(steps=[("onehot", OneHotEncoder(handle_unknown="ignore"))])
    pre = ColumnTransformer(
        transformers=[("num", numeric, numeric_cols), ("cat", categorical, categorical_cols)]
    )
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=8, random_state=42, class_weight="balanced_subsample"
    )
    pipe = Pipeline(steps=[("pre", pre), ("clf", clf)])
    return pipe
