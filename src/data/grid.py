"""Batas provinsi Sumatera (geoBoundaries, CC BY 4.0) dan grid sel 0,5°.

Unduh:  python -m src.data.grid
Output: data/raw/boundary/idn_adm1.geojson, data/processed/cells.csv
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import shapely
from shapely.geometry import box, shape
from shapely.ops import unary_union

from .config import PROCESSED, RAW, load_params

GEOBOUNDARIES_API = "https://www.geoboundaries.org/api/current/gbOpen/IDN/ADM1/"
BOUNDARY_PATH = RAW / "boundary" / "idn_adm1.geojson"

# Nama di geoBoundaries bisa versi Indonesia atau Inggris; semua dinormalisasi ke nama params.yaml.
ALIASES = {
    "aceh": "Aceh", "nanggroeacehdarussalam": "Aceh",
    "sumaterautara": "Sumatera Utara", "northsumatra": "Sumatera Utara", "sumatrautara": "Sumatera Utara",
    "sumaterabarat": "Sumatera Barat", "westsumatra": "Sumatera Barat", "sumatrabarat": "Sumatera Barat",
    "riau": "Riau",
    "jambi": "Jambi",
    "sumateraselatan": "Sumatera Selatan", "southsumatra": "Sumatera Selatan", "sumatraselatan": "Sumatera Selatan",
    "bengkulu": "Bengkulu",
    "lampung": "Lampung",
    "kepulauanbangkabelitung": "Kepulauan Bangka Belitung", "bangkabelitung": "Kepulauan Bangka Belitung",
    "bangkabelitungislands": "Kepulauan Bangka Belitung",
    "kepulauanriau": "Kepulauan Riau", "riauislands": "Kepulauan Riau",
}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())


def download_boundary(dest: Path = BOUNDARY_PATH) -> Path:
    if dest.exists():
        print(f"[boundary] sudah ada: {dest}")
        return dest
    meta = requests.get(GEOBOUNDARIES_API, timeout=60).json()
    url = meta.get("simplifiedGeometryGeoJSON") or meta["gjDownloadURL"]
    print(f"[boundary] unduh {url}")
    r = requests.get(url, timeout=300)
    r.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(r.content)
    return dest


def load_provinces(path: Path, wanted: list[str]) -> dict[str, shapely.Geometry]:
    gj = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, list] = {}
    seen = []
    for feat in gj["features"]:
        name = feat["properties"].get("shapeName", "")
        seen.append(name)
        canon = ALIASES.get(_norm(name))
        if canon in wanted:
            out.setdefault(canon, []).append(shape(feat["geometry"]).buffer(0))
    missing = set(wanted) - set(out)
    if missing:
        raise ValueError(f"Provinsi tidak ditemukan di {path}: {sorted(missing)}. Nama yang ada: {sorted(seen)}")
    return {k: unary_union(v) for k, v in out.items()}


def build_cells(provinces: dict[str, shapely.Geometry], bbox, grid_deg: float, min_land_frac: float) -> pd.DataFrame:
    west, south, east, north = bbox
    lons = np.arange(west, east, grid_deg)
    lats = np.arange(south, north, grid_deg)
    rows = []
    for i, lat0 in enumerate(lats):
        for j, lon0 in enumerate(lons):
            cell = box(lon0, lat0, lon0 + grid_deg, lat0 + grid_deg)
            overlaps = {p: cell.intersection(g).area for p, g in provinces.items()}
            prov, _ = max(overlaps.items(), key=lambda kv: kv[1])
            land = sum(overlaps.values()) / cell.area
            if land >= min_land_frac:
                rows.append({
                    "cell_id": f"r{i:02d}c{j:02d}", "row": i, "col": j,
                    "lat": round(lat0 + grid_deg / 2, 4), "lon": round(lon0 + grid_deg / 2, 4),
                    "province": prov, "land_frac": round(land, 3),
                })
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--boundary", type=Path, default=None, help="pakai file GeoJSON lokal (lewati unduhan)")
    args = ap.parse_args(argv)
    p = load_params()
    path = args.boundary or download_boundary()
    provinces = load_provinces(path, p["region"]["provinces"])
    cells = build_cells(provinces, p["region"]["bbox"], p["region"]["grid_deg"], p["region"]["min_land_frac"])
    PROCESSED.mkdir(parents=True, exist_ok=True)
    cells.to_csv(PROCESSED / "cells.csv", index=False)
    print(f"[grid] {len(cells)} sel -> {PROCESSED / 'cells.csv'}")
    print(cells.groupby("province").size().to_string())


if __name__ == "__main__":
    main()
