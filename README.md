# Prediksi Kemunculan Hotspot Karhutla Sumatera — MLOps Kelompok 10

[![CI](https://github.com/OWNER/mlops-kelompok10-hotspot-karhutla/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/mlops-kelompok10-hotspot-karhutla/actions/workflows/ci.yml)
[![Docker](https://github.com/OWNER/mlops-kelompok10-hotspot-karhutla/actions/workflows/docker.yml/badge.svg)](https://github.com/OWNER/mlops-kelompok10-hotspot-karhutla/actions/workflows/docker.yml)

> Ganti `OWNER` di dua baris badge di atas dengan username GitHub pemilik repo.

**Pengembangan Sistem Prediksi Kemunculan Hotspot Kebakaran Hutan dan Lahan di Pulau Sumatera Menggunakan
Machine Learning dengan Implementasi MLOps dan Pemantauan Data Drift** — Project Akhir MLOps, Sains Data ITERA.

## Masalah & dataset
Model memprediksi apakah **besok** muncul ≥ 1 hotspot (MODIS, confidence ≥ 30) di setiap sel grid 0,5° daratan
Sumatera, dari cuaca dan riwayat api sampai **hari ini**. Klasifikasi biner, data tidak seimbang.

| Data | Sumber | Lisensi |
|---|---|---|
| Hotspot MODIS C6.1 2014–2023 | NASA FIRMS | NASA Open Data |
| Cuaca harian (MERRA-2) | NASA POWER | Data publik NASA |
| Batas provinsi | geoBoundaries IDN ADM1 | CC BY 4.0 |

Split tetap berbasis tahun: train 2015–2019 · val 2020 · test 2021 · **data baru 2022–2023 (≈22%)** untuk drift & retraining.
Detail fitur, anti-kebocoran label, dan cara build: [data/README.md](data/README.md).

## Arsitektur
```
NASA FIRMS ─┐
NASA POWER ─┼─► dvc repro (grid → download → build → validate/pandera) ─► data/processed/*.parquet
geoBoundaries┘                                                                 │
                       ┌───────────────────────────────────────────────────────┘
                       ▼
        src.models.train  ──►  MLflow (≥10 run, 4 algoritma, Optuna nested)  ──►  Registry @champion
                                                                                     │
         logs/predictions.jsonl ◄── FastAPI /predict (Docker) ◄── models:/hotspot-karhutla@champion
                 │
                 ▼
        src.monitoring.drift (Evidently + PSI + F1)  ── pemicu? ──►  src.models.retrain (v2 @challenger)
                                                                        │ lolos kriteria
                                                                        ▼
                                                              v2 @champion → POST /reload
GitHub Actions: ruff · pytest (data, model, API, monitoring) · docker build + smoke test
```

## Menjalankan dari nol
Butuh Python 3.12, Git, Docker Desktop. Panduan lengkap untuk kelompok (buat repo, kolaborator, DVC, alur
kerja): **[TUTORIAL.md](TUTORIAL.md)**.

```bash
git clone https://github.com/OWNER/mlops-kelompok10-hotspot-karhutla.git
cd mlops-kelompok10-hotspot-karhutla
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
dvc pull                                  # ambil data dari remote DVC (atau: dvc repro untuk membangun ulang)
docker compose up -d --build              # MLflow http://localhost:5000 · API http://localhost:8000/docs
python -m src.models.train                # ≥10 run MLflow, model terbaik -> @champion
curl -X POST http://localhost:8000/reload # API memuat champion
```

Belum punya data asli? `python -m src.data.sample` membuat data **sintetis** berskema sama untuk mencoba pipeline.

## Demo siklus MLOps (6 langkah)
```bash
# 1. MLflow UI: http://localhost:5000  (run, perbandingan metrik, registry @champion)
# 2. Prediksi
curl http://localhost:8000/health
python scripts/send_batch.py --year 2022 --n 2000
# 3. Batch data baru -> laporan drift
python scripts/send_batch.py --year 2023 --n 2000
python -m src.monitoring.drift --batch 2023          # reports/drift_2023.html + .json (keputusan retraining)
# 4. Retraining -> v2 @challenger, tabel reports/v1_vs_v2.md
python -m src.models.retrain
# 5. Promosi bila lolos kriteria, lalu API memuat model baru
python -m src.models.retrain --promote   # atau: python -m src.models.registry promote --version <v>
curl -X POST http://localhost:8000/reload && curl http://localhost:8000/health
# 6. GitHub Actions hijau di tab Actions
```

## Kriteria (ditetapkan di awal, `params.yaml`)
| Hal | Aturan |
|---|---|
| Metrik utama | F1 kelas hotspot; recall & PR-AUC pendukung (bukan akurasi) |
| Ambang keputusan | dipilih di val: F1 tertinggi dengan recall ≥ 0,70 |
| Masuk @champion | F1 test ≥ 0,50 dan recall test ≥ 0,70 |
| Pemicu retraining | PSI fitur kunci > 0,2, atau > 30% kolom drift, atau F1 turun > 5 poin |
| Promosi v2 | F1 2023 naik ≥ 0,02, recall 2023 tidak turun, F1 test 2021 turun ≤ 0,02 |

## Hasil
| | v1 | v2 |
|---|---|---|
| F1 data baru 2023 | _isi dari reports/v1_vs_v2.md_ | |
| Recall data baru 2023 | | |
| F1 test 2021 | | |
| Run MLflow | _tautan/screenshot_ | |

## Struktur
```
.github/workflows/  ci.yml (lint+test) · docker.yml (build+smoke test)
api/                main.py (FastAPI: /health /predict /reload, logging prediksi) · schemas.py (Pydantic)
src/data/           grid, download_firms, download_power, build_dataset, validate (pandera), sample (sintetis)
src/features/       columns (daftar fitur) · preprocess (ColumnTransformer)
src/models/         train (MLflow+Optuna) · registry (alias) · retrain (v1 vs v2) · evaluate · baseline
src/monitoring/     drift (Evidently + PSI + aturan pemicu)
scripts/send_batch.py  simulasi trafik ke API
tests/              pytest: data, model, API, monitoring
dvc.yaml · params.yaml · Dockerfile · docker-compose.yml · MODEL_CARD.md · TUTORIAL.md
```

## Pembagian tugas
| Anggota | NIM | GitHub | Tanggung jawab |
|---|---|---|---|
| Tesalonika | | @tesaaalh | Data & DVC (K1), validasi |
| Aprilia | | @aprhtp | Eksperimen MLflow, tuning, registry (K2–K3) |
| Fiodora Alysa | | @fiodoraalysa20 | API FastAPI, Docker (K4) |
| Nurul Izzah Istiqomah | | @NurulIzzahIstiqomah | CI/CD & testing (K5), monitoring & retraining (K6–K7) |

## Atribusi
Kerangka kode disusun dengan bantuan AI assistant (Claude) dan telah ditinjau anggota kelompok.
Data: NASA FIRMS (DOI 10.5067/FIRMS/MODIS/MCD14ML), NASA LaRC POWER Project, geoBoundaries (Runfola dkk., 2020).
