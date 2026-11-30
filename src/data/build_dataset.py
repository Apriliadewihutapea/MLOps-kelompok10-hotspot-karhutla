"""Bangun dataset panel sel-grid x hari untuk prediksi kemunculan hotspot.

Unit observasi : (cell_id, date) — satu sel 0,5° di Sumatera pada satu hari.
Target         : hotspot = 1 bila ada >= 1 deteksi MODIS (confidence >= 30, type vegetasi) di sel itu pada hari t.
Fitur          : HANYA informasi s.d. hari t-1 (cuaca kemarin, akumulasi hujan, hari kering beruntun,
                 riwayat hotspot sel & tetangga) + atribut statis/kalender. Brightness/FRP/confidence
                 TIDAK dipakai sebagai fitur (itu atribut deteksi pada hari t -> kebocoran label).

Jalankan: python -m src.data.build_dataset
Output  : data/processed/dataset.parquet (+ train/val/test/new_data.parquet, metadata.json)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.ops import unary_union

from ..features.columns import FEATURES, KEYS, TARGET, TARGET_SIDE
from .config import PROCESSED, RAW, load_params
from .grid import BOUNDARY_PATH, load_provinces

WEATHER = ["PRECTOTCORR", "T2M", "T2M_MAX", "RH2M", "WS2M", "GWETTOP"]


# ---------------------------------------------------------------- FIRMS
def load_firms(firms_dir: Path, min_conf: float, vegetation_only: bool) -> pd.DataFrame:
    files = sorted(Path(firms_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"Tidak ada CSV FIRMS di {firms_dir}. Jalankan python -m src.data.download_firms")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.columns = [c.lower() for c in df.columns]
    conf = df["confidence"]
    if not pd.api.types.is_numeric_dtype(conf):                 # jaga-jaga file VIIRS (l/n/h)
        conf = conf.map({"l": 20, "n": 50, "h": 90}).fillna(pd.to_numeric(conf, errors="coerce"))
    keep = conf >= min_conf
    if vegetation_only and "type" in df.columns:
        keep &= df["type"].fillna(0).astype(int) == 0
    df = df.loc[keep, ["latitude", "longitude", "acq_date"]].copy()
    df["date"] = pd.to_datetime(df["acq_date"]).dt.normalize()
    return df.drop(columns="acq_date").drop_duplicates()


def count_per_cell(points: pd.DataFrame, cells: pd.DataFrame, land, bbox, grid_deg) -> pd.DataFrame:
    """Hitung deteksi per (sel, hari). Titik di luar daratan Sumatera (mis. Semenanjung Malaysia) dibuang."""
    inside = shapely.contains_xy(land, points["longitude"].to_numpy(), points["latitude"].to_numpy())
    pts = points.loc[inside].copy()
    west, south = bbox[0], bbox[1]
    pts["row"] = np.floor((pts["latitude"] - south) / grid_deg).astype(int)
    pts["col"] = np.floor((pts["longitude"] - west) / grid_deg).astype(int)
    pts = pts.merge(cells[["cell_id", "row", "col"]], on=["row", "col"], how="inner")
    return pts.groupby(KEYS).size().rename("target_count").reset_index()


# ---------------------------------------------------------------- fitur
def _dry_streak(precip: pd.Series, dry_mm: float) -> pd.Series:
    dry = (precip < dry_mm).astype(int)
    grp = (dry == 0).cumsum()
    return dry.groupby(grp).cumsum()


def neighbor_counts(panel: pd.DataFrame, cells: pd.DataFrame) -> np.ndarray:
    """Jumlah hotspot di 8 sel tetangga pada hari yang sama (belum di-shift)."""
    dates = panel["date"].drop_duplicates().sort_values().to_numpy()
    nr, nc = cells["row"].max() + 3, cells["col"].max() + 3
    arr = np.zeros((len(dates), nr, nc), dtype=np.int32)
    t_idx = np.searchsorted(dates, panel["date"].to_numpy())
    rc = panel[["cell_id"]].merge(cells[["cell_id", "row", "col"]], on="cell_id", how="left")
    r, c = rc["row"].to_numpy() + 1, rc["col"].to_numpy() + 1
    arr[t_idx, r, c] = panel["target_count"].to_numpy()
    nbr = np.zeros_like(arr)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                nbr[:, 1:-1, 1:-1] += arr[:, 1 + dr:nr - 1 + dr, 1 + dc:nc - 1 + dc]
    return nbr[t_idx, r, c]


def build_features(panel: pd.DataFrame, cells: pd.DataFrame, dry_mm: float) -> pd.DataFrame:
    df = panel.sort_values(KEYS).reset_index(drop=True)
    df["nbr_count"] = neighbor_counts(df, cells)
    g = df.groupby("cell_id", sort=False)

    def lag(col, k=1):
        return g[col].shift(k)

    def roll(col, w, fn):   # jendela w hari yang berakhir di t-1
        return g[col].transform(lambda s: getattr(s.shift(1).rolling(w, min_periods=w), fn)())

    df["precip_lag1"] = lag("PRECTOTCORR")
    df["t2m_lag1"] = lag("T2M")
    df["t2m_max_lag1"] = lag("T2M_MAX")
    df["rh_lag1"] = lag("RH2M")
    df["wind_lag1"] = lag("WS2M")
    df["soil_wet_lag1"] = lag("GWETTOP")
    df["precip_7d"] = roll("PRECTOTCORR", 7, "sum")
    df["precip_30d"] = roll("PRECTOTCORR", 30, "sum")
    df["rh_mean_7d"] = roll("RH2M", 7, "mean")
    df["t2m_max_mean_7d"] = roll("T2M_MAX", 7, "mean")
    df["soil_wet_mean_7d"] = roll("GWETTOP", 7, "mean")
    df["dry_streak"] = g["PRECTOTCORR"].transform(lambda s: _dry_streak(s, dry_mm).shift(1))
    df["hs_lag1"] = lag("target_count")
    df["hs_sum_7d"] = roll("target_count", 7, "sum")
    df["hs_sum_30d"] = roll("target_count", 30, "sum")
    df["hs_nbr_lag1"] = lag("nbr_count")
    df["hs_nbr_sum_7d"] = roll("nbr_count", 7, "sum")

    doy = df["date"].dt.dayofyear
    df["month"] = df["date"].dt.month
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df[TARGET] = (df["target_count"] > 0).astype("int8")
    return df


def build_panel(cells, counts, weather, start, end, warmup_days) -> pd.DataFrame:
    dates = pd.date_range(pd.Timestamp(start) - pd.Timedelta(days=warmup_days), end, freq="D")
    idx = pd.MultiIndex.from_product([cells["cell_id"], dates], names=KEYS).to_frame(index=False)
    panel = idx.merge(counts, on=KEYS, how="left").fillna({"target_count": 0})
    panel["target_count"] = panel["target_count"].astype(int)
    w = weather[KEYS + WEATHER].copy()
    w["date"] = pd.to_datetime(w["date"])
    panel = panel.merge(w, on=KEYS, how="left")
    # isi celah kecil (<= 3 hari) data cuaca per sel
    panel = panel.sort_values(KEYS)
    panel[WEATHER] = panel.groupby("cell_id")[WEATHER].transform(lambda s: s.interpolate(limit=3, limit_area="inside"))
    return panel.merge(cells[["cell_id", "lat", "lon", "province", "land_frac"]], on="cell_id", how="left")


def assign_split(df: pd.DataFrame, sp: dict) -> pd.DataFrame:
    year = df["date"].dt.year
    df["split"] = "unused"
    for name, key in [("train", "train_years"), ("val", "val_years"), ("test", "test_years"),
                      ("new_data", "new_data_years")]:
        df.loc[year.isin(sp[key]), "split"] = name
    return df


def negative_sample(train: pd.DataFrame, ratio: int, random_state: int) -> pd.DataFrame:
    if not ratio:
        return train
    pos = train[train[TARGET] == 1]
    neg = train[train[TARGET] == 0]
    n = min(len(neg), ratio * len(pos))
    neg = neg.sample(n=n, random_state=random_state)
    return pd.concat([pos, neg]).sort_values(KEYS).reset_index(drop=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(params: dict, raw_dir: Path = RAW, out_dir: Path = PROCESSED, boundary: Path = BOUNDARY_PATH,
        cells: pd.DataFrame | None = None, weather: pd.DataFrame | None = None) -> pd.DataFrame:
    reg, per = params["region"], params["period"]
    cells = cells if cells is not None else pd.read_csv(out_dir / "cells.csv")
    weather = weather if weather is not None else pd.read_parquet(raw_dir / "power_daily.parquet")
    provinces = load_provinces(boundary, reg["provinces"])
    land = unary_union(list(provinces.values()))
    shapely.prepare(land)

    pts = load_firms(raw_dir / "firms", params["firms"]["min_confidence"], params["firms"]["vegetation_only"])
    counts = count_per_cell(pts, cells, land, reg["bbox"], reg["grid_deg"])
    panel = build_panel(cells, counts, weather, per["start"], per["end"], per["warmup_days"])
    df = build_features(panel, cells, params["features"]["dry_day_mm"])
    return finalize(df, params, out_dir)


def finalize(df: pd.DataFrame, params: dict, out_dir: Path) -> pd.DataFrame:
    """Buang masa warm-up, beri label split, simpan parquet + metadata (dipakai juga oleh data sampel)."""
    df = df[df["date"] >= pd.Timestamp(params["period"]["start"])].copy()
    df = assign_split(df, params["split"])
    df = df[KEYS + FEATURES + TARGET_SIDE + ["split"]].reset_index(drop=True)
    df["province"] = df["province"].astype("category")

    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "dataset.parquet", index=False)
    sp = params["split"]
    files = {}
    for name in ["train", "val", "test", "new_data"]:
        part = df[df["split"] == name].drop(columns="split")
        if name == "train":
            part = negative_sample(part, sp["train_neg_ratio"], sp["random_state"])
        part.to_parquet(out_dir / f"{name}.parquet", index=False)
        files[name] = {"rows": len(part), "positive_rate": round(float(part[TARGET].mean()), 4),
                       "sha256": sha256(out_dir / f"{name}.parquet")}
    counts_full = df["split"].value_counts().to_dict()
    meta = {
        "dataset_sha256": sha256(out_dir / "dataset.parquet"),
        "rows_total": len(df), "cells": int(df["cell_id"].nunique()),
        "date_range": [str(df["date"].min().date()), str(df["date"].max().date())],
        "positive_rate_total": round(float(df[TARGET].mean()), 4),
        "rows_per_split_full": {k: int(v) for k, v in counts_full.items()},
        "new_data_share": round(counts_full.get("new_data", 0) / len(df), 4),
        "files": files, "features": FEATURES, "target": TARGET,
        "random_state": sp["random_state"], "train_neg_ratio": sp["train_neg_ratio"],
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ["rows_total", "cells", "positive_rate_total", "new_data_share"]}))
    return df


def main():
    run(load_params())


if __name__ == "__main__":
    main()
