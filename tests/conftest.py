"""Fixture data sintetis kecil: batas provinsi, cuaca, dan titik FIRMS palsu (tanpa internet)."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from src.data.config import load_params
from src.data.grid import build_cells, load_provinces


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny")
    p = copy.deepcopy(load_params())
    p["region"].update(bbox=[100.0, 0.0, 102.0, 2.0], provinces=["Riau", "Jambi"])
    p["period"].update(start="2019-01-01", end="2023-12-31", warmup_days=45)
    p["split"].update(train_years=[2019, 2020], val_years=[2021], test_years=[2022], new_data_years=[2023])

    # "Riau" = setengah atas, "Jambi" = kiri bawah; kanan-bawah laut (sel dibuang)
    def poly(x0, y0, x1, y1):
        return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}
    gj = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"shapeName": "Riau"}, "geometry": poly(100, 1, 102, 2)},
        {"type": "Feature", "properties": {"shapeName": "Jambi"}, "geometry": poly(100, 0, 101, 1)},
    ]}
    boundary = root / "boundary.geojson"
    boundary.write_text(json.dumps(gj))
    cells = build_cells(load_provinces(boundary, ["Riau", "Jambi"]), p["region"]["bbox"], 0.5, 0.2)

    rng = np.random.default_rng(0)
    dates = pd.date_range("2018-11-01", "2023-12-31")
    w = pd.MultiIndex.from_product([cells.cell_id, dates], names=["cell_id", "date"]).to_frame(index=False)
    n = len(w)
    w["PRECTOTCORR"] = rng.gamma(0.6, 10, n)
    w["T2M"] = rng.normal(27, 1, n)
    w["T2M_MAX"] = w["T2M"] + 5
    w["RH2M"] = rng.uniform(55, 95, n)
    w["WS2M"] = rng.uniform(0.5, 4, n)
    w["GWETTOP"] = rng.uniform(0.3, 0.9, n)

    m = 4000
    pts = pd.DataFrame({
        "latitude": rng.uniform(0, 2, m), "longitude": rng.uniform(100, 102, m),
        "acq_date": rng.choice(dates, m).astype("datetime64[ns]").astype(str),
        "confidence": rng.integers(0, 101, m), "type": rng.choice([0, 0, 0, 2], m),
        "brightness": 320.0, "frp": 10.0,
    })
    raw = root / "raw"
    (raw / "firms").mkdir(parents=True)
    pts.to_csv(raw / "firms" / "fake.csv", index=False)
    return {"params": p, "root": root, "raw": raw, "boundary": boundary, "cells": cells,
            "weather": w, "points": pts}


@pytest.fixture(scope="session")
def sample_dir(tmp_path_factory):
    """Data sintetis berskema lengkap (src.data.sample) untuk tes model, API, dan monitoring."""
    from src.data.build_dataset import build_features, finalize
    from src.data.sample import simulate

    out = tmp_path_factory.mktemp("sample")
    p = load_params()
    panel, cells = simulate(p, n_cells=12, seed=1)
    finalize(build_features(panel, cells, p["features"]["dry_day_mm"]), p, out)
    return out


@pytest.fixture(scope="session")
def trained(sample_dir):
    """Model kecil (LogReg) yang dilatih pada data sampel + ambang dari val."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    from src.features.preprocess import make_preprocessor, split_xy
    from src.models.evaluate import best_threshold

    tr, va = (pd.read_parquet(sample_dir / f"{s}.parquet") for s in ("train", "val"))
    pipe = Pipeline([("prep", make_preprocessor(True)),
                     ("model", LogisticRegression(class_weight="balanced", max_iter=2000))]).fit(*split_xy(tr))
    Xv, yv = split_xy(va)
    return pipe, best_threshold(yv, pipe.predict_proba(Xv)[:, 1], 0.7)
