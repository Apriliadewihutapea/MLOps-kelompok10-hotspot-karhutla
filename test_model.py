"""Uji perilaku model & fungsi evaluasi/monitoring (K5: model test)."""
import numpy as np
import pandas as pd

from src.features.columns import FEATURES
from src.features.preprocess import split_xy, to_frame
from src.models.baseline import PersistenceClassifier
from src.models.evaluate import best_threshold, metrics

MIN_TEST_F1 = 0.30          # ambang minimum pada data uji kecil (sintetis)


def test_output_shape_and_probability_range(trained, sample_dir):
    pipe, _ = trained
    X, _ = split_xy(pd.read_parquet(sample_dir / "test.parquet"))
    proba = pipe.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.all((proba >= 0) & (proba <= 1))
    assert np.allclose(proba.sum(axis=1), 1)


def test_metric_above_minimum(trained, sample_dir):
    pipe, thr = trained
    X, y = split_xy(pd.read_parquet(sample_dir / "test.parquet"))
    m = metrics(y, pipe.predict_proba(X)[:, 1], thr)
    assert m["f1"] >= MIN_TEST_F1, m


def test_model_beats_persistence_baseline(trained, sample_dir):
    pipe, _ = trained
    X, y = split_xy(pd.read_parquet(sample_dir / "test.parquet"))
    base = PersistenceClassifier().fit(X, y)
    model_ap = metrics(y, pipe.predict_proba(X)[:, 1], 0.5)["pr_auc"]
    assert model_ap > metrics(y, base.predict_proba(X)[:, 1], 0.5)["pr_auc"]


def test_drier_weather_raises_risk(trained, sample_dir):
    """Uji arah: cuaca lebih kering + ada api kemarin tidak boleh menurunkan probabilitas."""
    pipe, _ = trained
    row = to_frame(pd.read_parquet(sample_dir / "val.parquet").head(1))
    dry = row.copy()
    dry[["dry_streak", "hs_lag1", "hs_sum_7d"]] += [20, 5, 10]
    dry[["precip_30d", "precip_7d"]] = 0
    assert pipe.predict_proba(dry)[0, 1] >= pipe.predict_proba(row)[0, 1]


def test_best_threshold_respects_min_recall():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.4 + rng.random(500) * 0.6, 0, 1)
    thr = best_threshold(y, p, min_recall=0.8)
    assert metrics(y, p, thr)["recall"] >= 0.8


def test_feature_list_has_no_leakage():
    assert not {"brightness", "frp", "confidence", "hotspot", "target_count"} & set(FEATURES)
