"""Preprocessing: pisahkan X/y dan bangun ColumnTransformer yang dipakai semua model."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .columns import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, PROVINCES, TARGET


def to_frame(X) -> pd.DataFrame:
    """Pastikan kolom & tipe konsisten (dipakai saat training dan di API)."""
    X = pd.DataFrame(X)[FEATURES].copy()
    X["province"] = X["province"].astype(str)
    X[NUMERIC_FEATURES] = X[NUMERIC_FEATURES].astype(float)
    return X


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return to_frame(df), df[TARGET].astype(int)


def make_preprocessor(scale: bool = True) -> ColumnTransformer:
    num = StandardScaler() if scale else "passthrough"
    cat = OneHotEncoder(categories=[PROVINCES], handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", num, NUMERIC_FEATURES), ("cat", cat, CATEGORICAL_FEATURES)])
