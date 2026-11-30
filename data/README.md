# Data — Prediksi Kemunculan Hotspot Karhutla Sumatera

## Sumber & lisensi
| Data | Sumber | Lisensi / ketentuan |
|---|---|---|
| Titik panas MODIS C6.1 (Terra+Aqua), 2014–2023 | NASA FIRMS, arsip per negara (`firms.modaps.eosdis.nasa.gov/data/country/`) | NASA Open Data, tanpa batasan penggunaan; sitasi: *MODIS Collection 6.1 NRT/SP Hotspot / Active Fire Detections MCD14ML, DOI 10.5067/FIRMS/MODIS/MCD14ML* |
| Cuaca harian (hujan, suhu, kelembapan, angin, kelembapan tanah) | NASA POWER Daily API (MERRA-2) | Data publik NASA, bebas dipakai; cantumkan "Data obtained from the NASA Langley Research Center POWER Project" |
| Batas provinsi (ADM1) | geoBoundaries gbOpen IDN ADM1 | CC BY 4.0 (Runfola dkk., 2020) |

## Desain dataset
- **Unit**: satu sel grid 0,5° (≈55 km) di daratan Sumatera × satu hari, 2015-01-01 s.d. 2023-12-31.
- **Target** `hotspot`: 1 bila ada ≥ 1 deteksi MODIS (confidence ≥ 30, `type == 0` vegetasi) di sel pada hari *t*. Titik di luar daratan Sumatera (mis. Semenanjung Malaysia) dibuang.
- **Fitur** (hanya informasi s.d. *t − 1*, agar bisa dipakai untuk prediksi "besok"):
  - cuaca kemarin: `precip_lag1, t2m_lag1, t2m_max_lag1, rh_lag1, wind_lag1, soil_wet_lag1`
  - akumulasi: `precip_7d, precip_30d, rh_mean_7d, t2m_max_mean_7d, soil_wet_mean_7d, dry_streak` (hari kering beruntun, hujan < 1 mm)
  - riwayat api: `hs_lag1, hs_sum_7d, hs_sum_30d` (sel sendiri), `hs_nbr_lag1, hs_nbr_sum_7d` (8 sel tetangga)
  - statis/kalender: `lat, lon, land_frac, province, month, doy_sin, doy_cos`
- **Anti kebocoran label**: brightness, FRP, confidence, scan/track **tidak** masuk dataset (itu atribut deteksi pada hari *t*). `target_count` hanya untuk analisis, jangan jadi fitur. `src/data/validate.py` memeriksa ini otomatis.

## Split tetap (berbasis waktu)
| Split | Tahun | Catatan |
|---|---|---|
| train | 2015–2019 | memuat tahun kebakaran besar 2015 & 2019; negatif di-*sample* maks. 3:1 (`random_state=42`) |
| val | 2020 | prevalensi asli, untuk tuning & ambang |
| test | 2021 | prevalensi asli |
| new_data | 2022–2023 (≈22% baris) | "data baru" untuk K6 drift & K7 retraining; 2023 = El Niño → drift kuat |

Hash SHA-256 tiap file dan proporsi positif tercatat di `data/processed/metadata.json` (log ke MLflow sebagai versi data).

## Cara membangun dari nol
```bash
pip install -r requirements.txt          # Python 3.12
python -m src.data.grid            # batas provinsi + grid sel  -> data/processed/cells.csv
python -m src.data.download_firms  # hotspot MODIS 2014–2023    -> data/raw/firms/
python -m src.data.download_power  # cuaca harian per sel (±180 request, ±15–30 menit, ada cache)
python -m src.data.build_dataset   # fitur + target + split      -> data/processed/*.parquet
python -m src.data.validate        # validasi skema & kebocoran
# atau cukup: dvc repro
```
Bila arsip negara FIRMS tidak bisa diunduh, salin `.env.example` ke `.env`, isi `FIRMS_MAP_KEY`
(gratis di https://firms.modaps.eosdis.nasa.gov/api/map_key/), lalu `export $(cat .env)` sebelum
menjalankan `download_firms`. Alternatif manual: minta "Archive Download" MODIS untuk Indonesia di
https://firms.modaps.eosdis.nasa.gov/download/ dan taruh CSV-nya di `data/raw/firms/`.

## DVC
```bash
dvc init && dvc remote add -d gdrive gdrive://<folder-id>   # atau remote lokal
dvc repro && dvc push
```

## Data sintetis (untuk mencoba tanpa internet)
`python -m src.data.sample` menulis data **palsu** berskema sama ke `data/processed/` (dipakai juga oleh CI).
Hapus/bangun ulang dengan `dvc repro` sebelum melatih model untuk laporan.
