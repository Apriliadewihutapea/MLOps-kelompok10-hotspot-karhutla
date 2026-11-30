"""Unduh titik panas (hotspot) NASA FIRMS MODIS untuk Indonesia.

Strategi (berurutan):
1. Arsip tahunan per negara (publik, tanpa login):
   https://firms.modaps.eosdis.nasa.gov/data/country/modis/<tahun>/modis_<tahun>_Indonesia.csv
2. Bila (1) gagal dan env FIRMS_MAP_KEY di-set: FIRMS Area API per 10 hari (MODIS_SP, lalu MODIS_NRT).
   MAP_KEY gratis: https://firms.modaps.eosdis.nasa.gov/api/map_key/  (simpan di .env, JANGAN di-commit)
3. Manual: taruh CSV hasil "Archive Download" (https://firms.modaps.eosdis.nasa.gov/download/)
   ke data/raw/firms/ ; semua *.csv di folder itu akan dibaca build_dataset.

Jalankan: python -m src.data.download_firms
"""
from __future__ import annotations

import io
import os
import time
from datetime import date, timedelta

import pandas as pd
import requests

from .config import RAW, load_params

FIRMS_DIR = RAW / "firms"
COUNTRY_URL = "https://firms.modaps.eosdis.nasa.gov/data/country/modis/{year}/modis_{year}_{country}.csv"
AREA_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{source}/{bbox}/{days}/{date}"


def _bbox_filter(df: pd.DataFrame, bbox) -> pd.DataFrame:
    w, s, e, n = bbox
    return df[df.longitude.between(w, e) & df.latitude.between(s, n)]


def from_country_archive(year: int, country: str, bbox) -> pd.DataFrame | None:
    url = COUNTRY_URL.format(year=year, country=country)
    r = requests.get(url, timeout=600)
    if r.status_code != 200 or not r.text.startswith("latitude"):
        print(f"[firms] arsip negara {year} tidak tersedia (HTTP {r.status_code})")
        return None
    return _bbox_filter(pd.read_csv(io.StringIO(r.text)), bbox)


def from_area_api(year: int, bbox, key: str) -> pd.DataFrame:
    start, end = date(year, 1, 1), date(year, 12, 31)
    bbox_s = ",".join(str(x) for x in bbox)
    parts, d = [], start
    while d <= end:
        days = min(10, (end - d).days + 1)
        for source in ("MODIS_SP", "MODIS_NRT"):
            url = AREA_URL.format(key=key, source=source, bbox=bbox_s, days=days, date=d.isoformat())
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            if r.text.startswith("latitude"):
                chunk = pd.read_csv(io.StringIO(r.text))
                if len(chunk):
                    parts.append(chunk)
                    break
        d += timedelta(days=days)
        time.sleep(0.5)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main():
    p = load_params()
    start = pd.Timestamp(p["period"]["start"]) - pd.Timedelta(days=p["period"]["warmup_days"])
    end = pd.Timestamp(p["period"]["end"])
    bbox = p["region"]["bbox"]
    key = os.environ.get("FIRMS_MAP_KEY")
    FIRMS_DIR.mkdir(parents=True, exist_ok=True)
    for year in range(start.year, end.year + 1):
        out = FIRMS_DIR / f"modis_{year}_sumatera.csv"
        if out.exists():
            print(f"[firms] sudah ada: {out.name}")
            continue
        df = from_country_archive(year, p["firms"]["country"], bbox)
        if df is None:
            if not key:
                raise SystemExit(f"Gagal unduh FIRMS {year}. Set FIRMS_MAP_KEY (lihat docstring) "
                                 f"atau taruh CSV manual di {FIRMS_DIR}")
            df = from_area_api(year, bbox, key)
        df.to_csv(out, index=False)
        print(f"[firms] {year}: {len(df):,} deteksi -> {out.name}")


if __name__ == "__main__":
    main()
