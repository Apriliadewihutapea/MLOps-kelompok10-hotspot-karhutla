import pandas as pd
import pytest

try:
    from pandera.pandas.errors import SchemaErrors
except ImportError:
    from pandera.errors import SchemaErrors

from src.data import build_dataset as bd
from src.data.validate import check_leakage, check_splits, make_schema, validate_dir


@pytest.fixture(scope="module")
def built(tiny):
    out = tiny["root"] / "processed"
    df = bd.run(tiny["params"], raw_dir=tiny["raw"], out_dir=out, boundary=tiny["boundary"],
                cells=tiny["cells"], weather=tiny["weather"])
    return df, out


def test_cells_only_on_land(tiny):
    c = tiny["cells"]
    assert len(c) == 12                      # 8 sel Riau + 4 sel Jambi, 4 sel laut dibuang
    assert set(c.province) == {"Riau", "Jambi"}


def test_points_in_sea_and_low_conf_dropped(tiny, built):
    df, _ = built
    p = tiny["points"]
    sea = (p.latitude < 1) & (p.longitude > 101)
    assert df["target_count"].sum() < len(p[~sea & (p.confidence >= 30) & (p.type == 0)]) + 1
    assert df["target_count"].sum() > 0


def test_features_use_only_past(built):
    df, _ = built
    d = df.sort_values(bd.KEYS)
    for _cid, g in d.groupby("cell_id"):
        g = g.reset_index(drop=True)
        # hs_lag1 di hari t == jumlah hotspot hari t-1
        assert (g["hs_lag1"].iloc[1:].to_numpy() == g["target_count"].iloc[:-1].to_numpy()).all()
        break


def test_no_leaky_columns(built):
    df, _ = built
    check_leakage(df)
    assert "brightness" not in df.columns and "frp" not in df.columns


def test_schema_and_splits(tiny, built):
    _, out = built
    parts = validate_dir(tiny["params"], out)
    check_splits(parts, tiny["params"])
    assert set(parts) == {"train", "val", "test", "new_data"}


def test_negative_sampling_is_reproducible(built):
    df, _ = built
    tr = df[df.split == "train"]
    a = bd.negative_sample(tr, 3, 42)
    b = bd.negative_sample(tr, 3, 42)
    pd.testing.assert_frame_equal(a, b)
    assert (a.hotspot == 0).sum() <= 3 * (a.hotspot == 1).sum()


def test_schema_rejects_bad_values(tiny, built):
    df, _ = built
    bad = df[df.split == "test"].drop(columns="split").head(50).copy()
    bad.loc[bad.index[0], "rh_lag1"] = 150
    with pytest.raises(SchemaErrors):
        make_schema(tiny["params"]).validate(bad, lazy=True)


def test_neighbor_counts():
    cells = pd.DataFrame({"cell_id": ["r00c00", "r00c01", "r01c00", "r05c05"],
                          "row": [0, 0, 1, 5], "col": [0, 1, 0, 5]})
    panel = pd.DataFrame({"cell_id": cells.cell_id, "date": pd.Timestamp("2020-01-01"),
                          "target_count": [3, 0, 0, 0]}).sort_values(bd.KEYS)
    nbr = dict(zip(panel.cell_id, bd.neighbor_counts(panel, cells), strict=False))
    assert nbr == {"r00c00": 0, "r00c01": 3, "r01c00": 3, "r05c05": 0}


def test_power_json_parser():
    from src.data.download_power import power_json_to_frame
    js = {"properties": {"parameter": {"T2M": {"20200101": 27.1, "20200102": -999.0},
                                       "PRECTOTCORR": {"20200101": 0.0, "20200102": 12.5}}}}
    df = power_json_to_frame(js, "r00c00")
    assert list(df.columns[:2]) == ["cell_id", "date"]
    assert df["T2M"].isna().sum() == 1 and df["PRECTOTCORR"].iloc[1] == 12.5
