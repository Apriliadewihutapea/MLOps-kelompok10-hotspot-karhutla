"""Validasi data sebelum training (K1): skema kolom, tipe, rentang nilai, nilai hilang, kebocoran.

Jalankan: python -m src.data.validate            (memvalidasi data/processed/*.parquet)
Keluar dengan kode != 0 bila ada pelanggaran, sehingga bisa dipakai di dvc.yaml dan CI.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

try:
    import pandera.pandas as pa
except ImportError:  # pandera < 0.24
    import pandera as pa

from ..features.columns import FEATURES, KEYS, TARGET, TARGET_SIDE
from .config import PROCESSED, load_params

LEAKY = {"brightness", "bright_t31", "bright_ti4", "bright_ti5", "frp", "confidence", "scan", "track"}


def make_schema(params: dict) -> pa.DataFrameSchema:
    w, s, e, n = params["region"]["bbox"]
    nn = {"nullable": False}
    return pa.DataFrameSchema(
        {
            "cell_id": pa.Column(str, pa.Check.str_matches(r"^r\d{2}c\d{2}$"), **nn),
            "date": pa.Column("datetime64[ns]", pa.Check.in_range(pd.Timestamp(params["period"]["start"]),
                                                                  pd.Timestamp(params["period"]["end"])), **nn),
            "lat": pa.Column(float, pa.Check.in_range(s, n), **nn),
            "lon": pa.Column(float, pa.Check.in_range(w, e), **nn),
            "land_frac": pa.Column(float, pa.Check.in_range(0, 1.0001), **nn),
            "province": pa.Column("category", pa.Check.isin(params["region"]["provinces"]), **nn),
            "month": pa.Column(int, pa.Check.in_range(1, 12), **nn),
            "doy_sin": pa.Column(float, pa.Check.in_range(-1, 1), **nn),
            "doy_cos": pa.Column(float, pa.Check.in_range(-1, 1), **nn),
            "precip_lag1": pa.Column(float, pa.Check.in_range(0, 500), **nn),
            "t2m_lag1": pa.Column(float, pa.Check.in_range(5, 40), **nn),
            "t2m_max_lag1": pa.Column(float, pa.Check.in_range(5, 45), **nn),
            "rh_lag1": pa.Column(float, pa.Check.in_range(0, 100), **nn),
            "wind_lag1": pa.Column(float, pa.Check.in_range(0, 40), **nn),
            "soil_wet_lag1": pa.Column(float, pa.Check.in_range(0, 1), **nn),
            "precip_7d": pa.Column(float, pa.Check.in_range(0, 2000), **nn),
            "precip_30d": pa.Column(float, pa.Check.in_range(0, 5000), **nn),
            "rh_mean_7d": pa.Column(float, pa.Check.in_range(0, 100), **nn),
            "t2m_max_mean_7d": pa.Column(float, pa.Check.in_range(5, 45), **nn),
            "soil_wet_mean_7d": pa.Column(float, pa.Check.in_range(0, 1), **nn),
            "dry_streak": pa.Column(float, pa.Check.ge(0), **nn),
            "hs_lag1": pa.Column(float, pa.Check.ge(0), **nn),
            "hs_sum_7d": pa.Column(float, pa.Check.ge(0), **nn),
            "hs_sum_30d": pa.Column(float, pa.Check.ge(0), **nn),
            "hs_nbr_lag1": pa.Column(float, pa.Check.ge(0), **nn),
            "hs_nbr_sum_7d": pa.Column(float, pa.Check.ge(0), **nn),
            "hotspot": pa.Column("int8", pa.Check.isin([0, 1]), **nn),
            "target_count": pa.Column(int, pa.Check.ge(0), **nn),
        },
        checks=[
            pa.Check(lambda d: ~d.duplicated(KEYS), error="duplikat (cell_id, date)"),
            pa.Check(lambda d: (d["hotspot"] == (d["target_count"] > 0)).all(), error="target tidak konsisten"),
            pa.Check(lambda d: (d["hs_sum_7d"] >= d["hs_lag1"]).all(), error="rolling < lag1"),
        ],
        strict=False, coerce=True,
    )


def check_leakage(df: pd.DataFrame) -> None:
    bad = (set(FEATURES) & (LEAKY | set(TARGET_SIDE)))
    assert not bad, f"Kolom bocor dipakai sebagai fitur: {bad}"
    assert not (LEAKY & set(df.columns)), f"Kolom atribut deteksi ada di dataset: {LEAKY & set(df.columns)}"


def check_splits(parts: dict[str, pd.DataFrame], params: dict) -> None:
    sp = params["split"]
    years = {k: set(v["date"].dt.year.unique()) for k, v in parts.items()}
    for name, key in [("train", "train_years"), ("val", "val_years"), ("test", "test_years"),
                      ("new_data", "new_data_years")]:
        assert years[name] <= set(sp[key]), f"{name} berisi tahun di luar konfigurasi: {years[name]}"
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not (years[a] & years[b]), f"split {a} dan {b} tumpang tindih"
    for name, d in parts.items():
        assert d[TARGET].nunique() == 2, f"split {name} hanya punya satu kelas"


def validate_dir(params: dict, out_dir=PROCESSED) -> dict[str, pd.DataFrame]:
    schema = make_schema(params)
    parts = {}
    for name in ["train", "val", "test", "new_data"]:
        df = pd.read_parquet(out_dir / f"{name}.parquet")
        check_leakage(df)
        parts[name] = schema.validate(df, lazy=True)
        print(f"[validate] {name}: {len(df):,} baris OK, positif {df[TARGET].mean():.2%}")
    check_splits(parts, params)
    return parts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=PROCESSED)
    args = ap.parse_args(argv)
    try:
        validate_dir(load_params(), args.data_dir)
    except (pa.errors.SchemaErrors, AssertionError) as e:
        print(f"[validate] GAGAL:\n{e}")
        sys.exit(1)
    print("[validate] semua cek lolos")


if __name__ == "__main__":
    main()
