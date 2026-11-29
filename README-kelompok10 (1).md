# Prediksi Hotspot Karhutla Sumatera MLOps

[![CI](https://github.com/Apriliadewihutapea/MLOps-kelompok10-hotspot-karhutla/actions/workflows/ci.yml/badge.svg)](https://github.com/Apriliadewihutapea/MLOps-kelompok10-hotspot-karhutla/actions/workflows/ci.yml)
[![Docker](https://github.com/Apriliadewihutapea/MLOps-kelompok10-hotspot-karhutla/actions/workflows/docker.yml/badge.svg)](https://github.com/Apriliadewihutapea/MLOps-kelompok10-hotspot-karhutla/actions/workflows/docker.yml)

Judul tugas besar:

**Pengembangan Sistem Prediksi Kemunculan Hotspot Kebakaran Hutan dan Lahan di Pulau
Sumatera Menggunakan Machine Learning dengan Implementasi MLOps dan Pemantauan Data Drift**

Proyek ini memprediksi apakah besok muncul hotspot kebakaran di setiap sel grid
0,5° (sekitar 55 km) di daratan Sumatera. Prediksi dibuat dari cuaca dan riwayat
hotspot sampai hari ini. Model terpilih disajikan melalui API, dipantau terhadap
data drift, lalu dilatih ulang ketika pola data berubah.

Repositori: https://github.com/Apriliadewihutapea/MLOps-kelompok10-hotspot-karhutla

## Status proyek

Kode untuk ketujuh komponen sudah tersedia: pembangunan dataset, validasi,
training dan tracking, registry, API, CI, monitoring drift, dan retraining.
Seluruh alur sudah diuji dengan data sintetis (`src/data/sample.py`). Data
sintetis hanya dipakai untuk menguji pipeline dan CI, bukan untuk hasil laporan.

Dataset asli belum dibangun. Data diunduh dari NASA FIRMS dan NASA POWER dengan
`dvc repro`, kemudian dilacak di remote DVC. Hasil eksperimen, perbandingan v1-v2,
dan screenshot MLflow diisi setelah training dengan data asli.

Label yang diprediksi adalah deteksi satelit MODIS, bukan luas area terbakar.
Kebakaran di bawah awan tebal, asap, atau yang terlalu kecil dapat tidak terdeteksi,
sehingga label 0 berarti "tidak terdeteksi", belum tentu "tidak ada api".

## Rumusan masalah

| Aspek | Keterangan |
|---|---|
| Pertanyaan | Apakah pada hari *t* muncul minimal satu hotspot di sel grid tersebut? |
| Jenis masalah | Klasifikasi biner dengan kelas positif minoritas |
| Unit data | Satu sel grid 0,5° × satu hari, 2015–2023 |
| Informasi yang dipakai | Cuaca dan riwayat hotspot sampai hari *t − 1* |
| Pengguna | BPBD provinsi, Manggala Agni, dan dinas kehutanan untuk prioritas patroli |

## Dataset

| Data | Sumber | Isi | Lisensi |
|---|---|---|---|
| Hotspot MODIS C6.1 | [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) | Titik panas Terra dan Aqua 2014–2023, menjadi label | NASA Open Data, wajib sitasi |
| Cuaca harian | [NASA POWER](https://power.larc.nasa.gov/) (MERRA-2) | Hujan, suhu, kelembapan, angin, kelembapan tanah | Data publik NASA, wajib atribusi |
| Batas provinsi | [geoBoundaries](https://www.geoboundaries.org/) IDN ADM1 | 10 provinsi Sumatera | CC BY 4.0 |

Target `hotspot` bernilai 1 bila terdapat minimal satu deteksi MODIS dengan
confidence ≥ 30 dan tipe vegetasi di sel tersebut pada hari *t*.

Fitur yang dipakai berjumlah 24 dan seluruhnya berasal dari hari *t − 1* atau sebelumnya:

| Kelompok | Fitur |
|---|---|
| Cuaca kemarin | `precip_lag1`, `t2m_lag1`, `t2m_max_lag1`, `rh_lag1`, `wind_lag1`, `soil_wet_lag1` |
| Akumulasi kekeringan | `precip_7d`, `precip_30d`, `rh_mean_7d`, `t2m_max_mean_7d`, `soil_wet_mean_7d`, `dry_streak` |
| Riwayat hotspot | `hs_lag1`, `hs_sum_7d`, `hs_sum_30d`, `hs_nbr_lag1`, `hs_nbr_sum_7d` |
| Lokasi dan musim | `lat`, `lon`, `land_frac`, `province`, `month`, `doy_sin`, `doy_cos` |

Brightness, FRP, dan confidence tidak dipakai sebagai fitur karena merupakan
atribut deteksi pada hari yang diprediksi. Pemeriksaan kebocoran label ini
dijalankan otomatis oleh `src/data/validate.py`.

Pembagian data tetap dan berbasis tahun, dengan `random_state = 42`:

| Split | Tahun | Penggunaan |
|---|---|---|
| Train | 2015–2019 | Training v1; negatif di-sample maksimal 3:1 |
| Validation | 2020 | Tuning Optuna dan pemilihan ambang keputusan |
| Test | 2021 | Evaluasi akhir dan syarat promosi awal |
| Data baru | 2022–2023 (±22% baris) | Simulasi data produksi untuk drift (K6) dan retraining (K7) |

Tahun 2023 adalah tahun El Niño dengan kebakaran besar, sehingga diharapkan
memunculkan drift yang jelas. Rincian lengkap ada di `data/README.md`.

## Model yang dibandingkan

| Model | Konfigurasi | Peran |
|---|---|---|
| Persistensi | Hotspot besok = ada hotspot hari ini di sel atau tetangganya | Baseline aturan |
| Logistic Regression | `C` = 0,1; 1; 10, `class_weight="balanced"` | Baseline ML |
| Random Forest | 2 konfigurasi kedalaman dan `min_samples_leaf` | Model pembanding |
| LightGBM | Tuning Optuna 15 trial sebagai nested runs | Kandidat utama |

Total run MLflow minimal 22. Setiap run mencatat parameter, metrik train,
validation, dan test, hash data dari `metadata.json`, git commit, confusion
matrix, serta kurva precision-recall.

## Metrik dan syarat promosi

Semua ambang ditetapkan di `params.yaml` sebelum eksperimen.

| Keputusan | Aturan |
|---|---|
| Metrik utama | F1 kelas hotspot, didukung recall dan PR-AUC |
| Pemilihan model | PR-AUC validation tertinggi |
| Ambang keputusan | F1 tertinggi di validation dengan recall ≥ 0,70 |
| Menjadi `champion` | F1 test ≥ 0,50 dan recall test ≥ 0,70 |
| Pemicu retraining | PSI fitur kunci > 0,2, lebih dari 30% kolom drift, atau F1 turun > 5 poin |
| Promosi v2 | F1 2023 naik ≥ 0,02, recall 2023 tidak turun, dan F1 test 2021 turun ≤ 0,02 |

Akurasi tidak dipakai sebagai metrik utama karena model yang selalu menebak
"tidak ada hotspot" sudah memperoleh akurasi di atas 90%.

## Pipeline MLOps

Data mentah diunduh dan diolah melalui pipeline DVC
(`grid → download_firms → download_power → build → validate`). Training mencatat
setiap run di MLflow, lalu model terbaik didaftarkan ke registry. Model menjadi
`champion` bila memenuhi syarat promosi; bila belum, model didaftarkan sebagai
`challenger`.

API memuat model dari `models:/hotspot-karhutla@champion` dan mencatat setiap
prediksi ke `logs/predictions.jsonl`. Batch data baru dan log prediksi dibandingkan
dengan data train menggunakan Evidently dan PSI. Jika aturan pemicu terpenuhi,
retraining menghasilkan v2 sebagai `challenger`. Versi aktif ditampilkan melalui
`/health`, dan API memuat champion baru melalui `/reload` tanpa mengubah kode.

```text
NASA FIRMS, NASA POWER, geoBoundaries
        |
        v
dvc repro: grid -> download -> build -> validate (pandera)
        |
        v
MLflow: 4 algoritma, >= 22 run, Optuna nested  -->  Registry @champion / @challenger
                                                            |
                                                            v
                                     FastAPI di Docker: /predict, /health, /reload
                                                            |
                                                            v
                                                 logs/predictions.jsonl
                                                            |
                                                            v
                         Evidently + PSI + F1 batch  -->  pemicu terpenuhi?
                                                            |
                                                            v
                       retrain v2 (train + 2022, dievaluasi di 2023) --> promosi bila lolos
```

## Struktur folder

```text
MLOps-kelompok10-hotspot-karhutla/
|-- .github/
|   `-- workflows/
|       |-- ci.yml
|       `-- docker.yml
|-- api/
|   |-- __init__.py
|   |-- main.py
|   `-- schemas.py
|-- data/
|   |-- raw/
|   |-- processed/
|   `-- README.md
|-- docker/
|   `-- mlflow.Dockerfile
|-- scripts/
|   `-- send_batch.py
|-- src/
|   |-- __init__.py
|   |-- data/
|   |   |-- __init__.py
|   |   |-- config.py
|   |   |-- grid.py
|   |   |-- download_firms.py
|   |   |-- download_power.py
|   |   |-- build_dataset.py
|   |   |-- validate.py
|   |   `-- sample.py
|   |-- features/
|   |   |-- __init__.py
|   |   |-- columns.py
|   |   `-- preprocess.py
|   |-- models/
|   |   |-- __init__.py
|   |   |-- baseline.py
|   |   |-- evaluate.py
|   |   |-- registry.py
|   |   |-- train.py
|   |   `-- retrain.py
|   `-- monitoring/
|       |-- __init__.py
|       `-- drift.py
|-- tests/
|   |-- conftest.py
|   |-- test_dataset.py
|   |-- test_model.py
|   |-- test_api.py
|   `-- test_monitoring.py
|-- reports/
|-- logs/
|-- .dockerignore
|-- .env.example
|-- .gitignore
|-- Dockerfile
|-- docker-compose.yml
|-- dvc.yaml
|-- params.yaml
|-- pyproject.toml
|-- requirements.txt
|-- requirements-serve.txt
|-- MODEL_CARD.md
|-- TUTORIAL.md
`-- README.md
```

File `.gitkeep` menjaga folder kosong tetap tercatat di Git. Folder `.dvc/` dan
`dvc.lock` muncul setelah `dvc init` dan `dvc repro` dijalankan.

## Isi folder

| Lokasi | Penggunaan |
|---|---|
| `data/raw/` | Data mentah FIRMS, POWER, dan batas provinsi, dilacak DVC |
| `data/processed/` | Dataset fitur, split train/val/test/new_data, dan `metadata.json` berisi hash |
| `src/data/` | Pembuatan grid, pengunduhan data, pembangunan fitur, validasi, dan data sintetis |
| `src/features/` | Daftar fitur dan preprocessing yang sama untuk training dan serving |
| `src/models/` | Training, evaluasi, baseline, registry, dan retraining |
| `src/monitoring/` | Laporan drift Evidently, PSI, dan aturan pemicu retraining |
| `api/` | Endpoint `/predict`, `/health`, `/reload`, dan validasi input Pydantic |
| `scripts/` | Pengiriman batch data baru ke API untuk simulasi produksi |
| `tests/` | Pengujian data, model, API, dan monitoring |
| `reports/` | Ringkasan training, laporan drift, dan perbandingan v1-v2 |
| `logs/` | Log prediksi API untuk monitoring |

## Pekerjaan sesuai ketentuan tugas

| Komponen | Target | Implementasi | Status |
|---|---|---|---|
| K1 | DVC, validasi, split tetap, dan data baru | `dvc.yaml`, `src/data/`, validasi pandera | Kode siap, data asli belum dibangun |
| K2 | Minimal 10 run, 3 algoritma termasuk baseline, tuning nested | `src/models/train.py` | Teruji dengan data sintetis |
| K3 | Registry dengan alias `champion` dan `challenger` | `src/models/registry.py` | Teruji dengan data sintetis |
| K4 | API, validasi JSON, versi model, logging, Docker Compose | `api/`, `Dockerfile`, `docker-compose.yml` | API teruji; build Docker diuji di CI |
| K5 | Lint, unit test, model test, API test, build Docker | `.github/workflows/`, `tests/` | 29 test lolos secara lokal |
| K6 | Laporan drift dan kinerja dengan pemicu retraining | `src/monitoring/drift.py` | Teruji dengan data sintetis |
| K7 | Retraining, evaluasi v1-v2, promosi berdasarkan kriteria | `src/models/retrain.py` | Teruji dengan data sintetis |

Training seluruh kandidat pada data sintetis memakan waktu sekitar 35 detik.
Waktu pada data asli perlu diukur kembali; ketentuan demo membatasinya kurang dari
15 menit di laptop atau Colab.

## Menjalankan proyek

Prasyarat: Python 3.12, Git, dan Docker Desktop. Proyek juga dapat dijalankan
di GitHub Codespaces melalui **Code → Codespaces → Create codespace on main**.

```bash
git clone https://github.com/Apriliadewihutapea/MLOps-kelompok10-hotspot-karhutla.git
cd MLOps-kelompok10-hotspot-karhutla
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

dvc pull                           # mengambil data dari remote DVC
# atau membangun ulang dari sumber NASA:
# dvc repro

docker compose up -d --build       # MLflow: http://localhost:5000, API: http://localhost:8000/docs
python -m src.models.train         # training dan registrasi model
curl -X POST http://localhost:8000/reload
curl http://localhost:8000/health
```

Untuk mencoba alur tanpa mengunduh data asli, jalankan `python -m src.data.sample`
sebelum training. Perintah ini menulis data sintetis ke `data/processed/`.

Jika unduhan arsip FIRMS gagal, buat MAP_KEY gratis di
https://firms.modaps.eosdis.nasa.gov/api/map_key/ lalu simpan di `.env`
mengikuti `.env.example`. File `.env` tidak boleh di-commit.

## Demo siklus MLOps

| Langkah | Perintah atau lokasi | Hasil |
|---|---|---|
| 1 | MLflow UI di `http://localhost:5000` | Daftar run, perbandingan metrik, model `champion` |
| 2 | `POST /predict` di `http://localhost:8000/docs` | Probabilitas dan prediksi hotspot |
| 3 | `python scripts/send_batch.py --year 2023` lalu `python -m src.monitoring.drift --batch 2023` | `reports/drift_2023.html` dan keputusan retraining |
| 4 | `python -m src.models.retrain` | Model v2 sebagai `challenger` dan `reports/v1_vs_v2.md` |
| 5 | `python -m src.models.retrain --promote` lalu `POST /reload` | Versi baru terlihat di `/health` bila v2 lolos |
| 6 | Tab **Actions** di GitHub | Workflow CI dan Docker hijau pada commit terakhir |

## Hasil

Bagian ini diisi setelah training dengan data asli.

| Metrik | v1 (`champion`) | v2 (`challenger`) |
|---|---|---|
| F1 data baru 2023 | | |
| Recall data baru 2023 | | |
| PR-AUC data baru 2023 | | |
| F1 test 2021 | | |
| Keputusan promosi | | |

Tautan run MLflow dan screenshot registry ditambahkan di bagian ini.

## Kerja kelompok

| No | Nama | NIM | Tanggung jawab |
|---|---|---|---|
| 1 | Anggota 1 | | Data, DVC, dan validasi (K1) |
| 2 | Anggota 2 | | Experiment tracking dan registry (K2–K3) |
| 3 | Anggota 3 | | API dan Docker (K4) |
| 4 | Anggota 4 | | CI, monitoring, dan retraining (K5–K7) |

Setiap anggota menggunakan branch fitur dan pull request ke `main`. Setiap PR
harus lolos CI dan direview minimal satu anggota lain. Commit, PR, dan lembar
kontribusi menjadi catatan pekerjaan tiap anggota. Panduan kerja ada di `TUTORIAL.md`.

## Sumber

- Ketentuan Project Akhir MLOps, Program Studi Sains Data ITERA.
- NASA FIRMS. MODIS Collection 6.1 Hotspot/Active Fire Detections MCD14ML. DOI: 10.5067/FIRMS/MODIS/MCD14ML.
- NASA Langley Research Center POWER Project.
- Runfola, D. dkk. (2020). geoBoundaries: A global database of political administrative boundaries. PLoS ONE 15(4).
- Sebagian kerangka kode disusun dengan bantuan AI assistant (Claude) dan telah ditinjau anggota kelompok.
