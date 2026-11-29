"""Daftar kolom fitur & target — satu sumber kebenaran untuk data, training, dan API."""

TARGET = "hotspot"
TARGET_SIDE = ["hotspot", "target_count"]          # kolom sisi label, JANGAN jadi fitur
KEYS = ["cell_id", "date"]

PROVINCES = [
    "Aceh", "Sumatera Utara", "Sumatera Barat", "Riau", "Jambi", "Sumatera Selatan",
    "Bengkulu", "Lampung", "Kepulauan Bangka Belitung", "Kepulauan Riau",
]

NUMERIC_FEATURES = [
    "lat", "lon", "land_frac", "month", "doy_sin", "doy_cos",
    "precip_lag1", "t2m_lag1", "t2m_max_lag1", "rh_lag1", "wind_lag1", "soil_wet_lag1",
    "precip_7d", "precip_30d", "rh_mean_7d", "t2m_max_mean_7d", "soil_wet_mean_7d", "dry_streak",
    "hs_lag1", "hs_sum_7d", "hs_sum_30d", "hs_nbr_lag1", "hs_nbr_sum_7d",
]
CATEGORICAL_FEATURES = ["province"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
