from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_classifier(config: dict, random_state: int):
    model_cfg = config.get("model", {})
    params = model_cfg.get("params", {})

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, lambda df: [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]),
            ("cat", categorical_transformer, lambda df: [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]),
        ],
        remainder="drop",
    )

    clf = LogisticRegression(
        solver=params.get("solver", "liblinear"),
        max_iter=int(params.get("max_iter", 1000)),
        C=float(params.get("C", 1.0)),
        random_state=int(random_state),
    )

    return Pipeline(steps=[("preprocess", preprocessor), ("classifier", clf)])
