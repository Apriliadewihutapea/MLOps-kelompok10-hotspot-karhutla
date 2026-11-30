"""Data SINTETIS berskema sama dengan dataset asli — untuk CI, unit test, dan mencoba pipeline
tanpa internet. JANGAN dipakai untuk laporan hasil model.

    python -m src.data.sample            # tulis ke data/processed/ (menimpa!)
    python -m src.data.sample --out data/sample

Pola yang disimulasikan: musim kemarau Jun–Okt, tahun El Niño (2015, 2019, 2023) lebih kering,
api lebih sering saat hari kering beruntun panjang & ada api kemarin (persisten), dan provinsi
Riau/Jambi/Sumsel lebih rawan. Tahun 2023 sengaja dibuat lebih kering -> drift. Mulai 2022 Lampung
dan Aceh menjadi lebih rawan (mis. pembukaan lahan baru) -> concept drift yang hanya bisa dipelajari
model yang dilatih ulang dengan data 2022.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..features.columns import PROVINCES
from .build_dataset import build_features, finalize
from .config import PROCESSED, load_params

RISKY = {"Riau": 1.2, "Jambi": 1.0, "Sumatera Selatan": 1.1, "Kepulauan Bangka Belitung": 0.3}
DRY_YEARS = {2015: 0.35, 2019: 0.45, 2023: 0.3}
NEW_RISK = {"Lampung": 2.0, "Aceh": 1.8}          # tambahan risiko mulai NEW_RISK_YEAR
NEW_RISK_YEAR = 2022


def make_cells(n_cells: int, rng) -> pd.DataFrame:
    side = int(np.ceil(np.sqrt(n_cells)))
    rows = []
    for k in range(n_cells):
        r, c = divmod(k, side)
        rows.append({"cell_id": f"r{r:02d}c{c:02d}", "row": r, "col": c, "lat": round(-5.75 + r * 0.5, 4),
                     "lon": round(95.25 + c * 0.5, 4), "province": PROVINCES[k % len(PROVINCES)],
                     "land_frac": round(float(rng.uniform(0.3, 1.0)), 3)})
    return pd.DataFrame(rows)


def simulate(params: dict, n_cells: int = 30, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    cells = make_cells(n_cells, rng)
    per = params["period"]
    dates = pd.date_range(pd.Timestamp(per["start"]) - pd.Timedelta(days=per["warmup_days"]), per["end"])
    n_d, n_c = len(dates), len(cells)
    month = dates.month.to_numpy()
    season = np.where((month >= 6) & (month <= 10), 0.45, 1.0)
    year_f = np.array([DRY_YEARS.get(y, 1.0) if 6 <= m <= 10 else 1.0 for y, m in zip(dates.year, month, strict=False)])
    mean_rain = 9.0 * season * year_f
    wet = rng.random((n_d, n_c)) < np.clip(0.55 * season * year_f + 0.15, 0, 1)[:, None]
    precip = np.where(wet, rng.gamma(1.2, (mean_rain / 0.7)[:, None], (n_d, n_c)), 0.0)
    risk = cells["province"].map(RISKY).fillna(-0.5).to_numpy()
    risk_new = risk + cells["province"].map(NEW_RISK).fillna(0).to_numpy()
    years = dates.year.to_numpy()

    counts = np.zeros((n_d, n_c), dtype=int)
    streak = np.zeros(n_c)
    rain30 = np.zeros(n_c)
    for t in range(n_d):
        if t:
            streak = np.where(precip[t - 1] < 1, streak + 1, 0)
            rain30 = precip[max(0, t - 30):t].sum(0)
            lam = np.exp(-2.0 + 0.12 * np.minimum(streak, 25) - 0.03 * rain30
                         + 1.6 * (risk_new if years[t] >= NEW_RISK_YEAR else risk)
                         + 1.8 * np.log1p(counts[t - 1]))
            counts[t] = rng.poisson(np.minimum(lam, 50))
    dryness = np.clip(1 - precip / 30, 0, 1)
    panel = pd.DataFrame({
        "cell_id": np.tile(cells["cell_id"], n_d), "date": np.repeat(dates, n_c),
        "target_count": counts.ravel(), "PRECTOTCORR": precip.ravel().round(2),
        "T2M": (26 + 1.5 * dryness + rng.normal(0, 0.6, (n_d, n_c))).ravel().round(2),
        "RH2M": np.clip(88 - 15 * dryness + rng.normal(0, 3, (n_d, n_c)), 30, 100).ravel().round(2),
        "WS2M": rng.uniform(0.5, 4, n_d * n_c).round(2),
        "GWETTOP": np.clip(0.85 - 0.35 * dryness + rng.normal(0, 0.04, (n_d, n_c)), 0.05, 1).ravel().round(3),
    })
    panel["T2M_MAX"] = (panel["T2M"] + rng.uniform(3, 7, len(panel))).round(2)
    panel = panel.merge(cells[["cell_id", "lat", "lon", "province", "land_frac"]], on="cell_id")
    return panel, cells


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=PROCESSED)
    ap.add_argument("--cells", type=int, default=30)
    args = ap.parse_args(argv)
    p = load_params()
    panel, cells = simulate(p, args.cells)
    df = build_features(panel, cells, p["features"]["dry_day_mm"])
    finalize(df, p, args.out)
    cells.to_csv(args.out / "cells.csv", index=False)
    print(f"[sample] data sintetis -> {args.out}")


if __name__ == "__main__":
    main()
