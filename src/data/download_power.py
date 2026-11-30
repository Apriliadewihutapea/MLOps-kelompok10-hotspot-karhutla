"""Unduh cuaca harian NASA POWER (MERRA-2, 0,5° x 0,625°) per pusat sel grid. Tanpa API key.

Dok API: https://power.larc.nasa.gov/docs/services/api/temporal/daily/
Jalankan (setelah src.data.grid): python -m src.data.download_power
Output: data/raw/power/<cell_id>.json (cache) dan data/raw/power_daily.parquet
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import requests

from .config import PROCESSED, RAW, load_params

POWER_DIR = RAW / "power"
URL = "https://power.larc.nasa.gov/api/temporal/daily/point"


def fetch_point(lat: float, lon: float, start: str, end: str, params: list[str], community: str) -> dict:
    q = {"parameters": ",".join(params), "community": community, "latitude": lat, "longitude": lon,
         "start": start, "end": end, "format": "JSON", "time-standard": "LST"}
    for attempt in range(5):
        try:
            r = requests.get(URL, params=q, timeout=180)
            if r.status_code == 200:
                return r.json()
            print(f"  HTTP {r.status_code}, ulang...")
        except requests.RequestException as e:
            print(f"  {e}, ulang...")
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Gagal unduh POWER untuk ({lat}, {lon})")


def power_json_to_frame(js: dict, cell_id: str) -> pd.DataFrame:
    par = js["properties"]["parameter"]
    df = pd.DataFrame(par)
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df = df.replace(-999.0, np.nan).rename_axis("date").reset_index()
    df.insert(0, "cell_id", cell_id)
    return df


def main():
    p = load_params()
    cells = pd.read_csv(PROCESSED / "cells.csv")
    start = (pd.Timestamp(p["period"]["start"]) - pd.Timedelta(days=p["period"]["warmup_days"])).strftime("%Y%m%d")
    end = pd.Timestamp(p["period"]["end"]).strftime("%Y%m%d")
    POWER_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for k, c in enumerate(cells.itertuples(), 1):
        cache = POWER_DIR / f"{c.cell_id}.json"
        if not cache.exists():
            print(f"[power] {k}/{len(cells)} {c.cell_id} ({c.lat}, {c.lon})")
            js = fetch_point(c.lat, c.lon, start, end, p["power"]["parameters"], p["power"]["community"])
            cache.write_text(json.dumps(js))
            time.sleep(p["power"]["sleep_seconds"])
        frames.append(power_json_to_frame(json.loads(cache.read_text()), c.cell_id))
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(RAW / "power_daily.parquet", index=False)
    print(f"[power] {len(out):,} baris -> {RAW / 'power_daily.parquet'}")


if __name__ == "__main__":
    main()
