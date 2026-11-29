<!-- Ganti semua "OWNER" di file ini dengan username GitHub pemilik repo (Ctrl+F → OWNER). -->

<div align="center">

# 🔥 Prediksi Kemunculan Hotspot Karhutla Sumatera

**Pengembangan Sistem Prediksi Kemunculan Hotspot Kebakaran Hutan dan Lahan di Pulau Sumatera
Menggunakan Machine Learning dengan Implementasi MLOps dan Pemantauan Data Drift**

[![CI](https://github.com/OWNER/mlops-kelompok10-hotspot-karhutla/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/mlops-kelompok10-hotspot-karhutla/actions/workflows/ci.yml)
[![Docker](https://github.com/OWNER/mlops-kelompok10-hotspot-karhutla/actions/workflows/docker.yml/badge.svg)](https://github.com/OWNER/mlops-kelompok10-hotspot-karhutla/actions/workflows/docker.yml)
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-tracking%20%2B%20registry-0194E2?logo=mlflow&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-data%20versioning-13ADC7?logo=dvc&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-serving-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)
![Evidently](https://img.shields.io/badge/Evidently-drift%20monitoring-ED0400)

Project Akhir **Machine Learning Operations** · Program Studi Sains Data · Institut Teknologi Sumatera
**Kelompok 10**


</div>

---

## 📌 Latar belakang

Kebakaran hutan dan lahan (karhutla) di Sumatera, terutama di Riau, Jambi, dan Sumatera Selatan, berulang
hampir setiap musim kemarau. Kebakaran besar terjadi pada **2015, 2019, dan 2023**, ketika kemarau panjang dan
El Niño membuat lahan gambut sangat kering. Kabut asapnya berdampak pada kesehatan, pendidikan, transportasi,
dan hubungan dengan negara tetangga.

Repositori ini membangun sistem yang **memprediksi apakah besok akan muncul hotspot** di setiap wilayah Sumatera,
lalu mengoperasikannya dengan praktik **MLOps**: data ter-versi, eksperimen terlacak, model ter-registry, API
dalam container, CI/CD, pemantauan data drift, dan retraining otomatis ketika pola data berubah.

| | |
|---|---|
| **Pertanyaan** | Apakah besok (hari *t*) muncul ≥ 1 hotspot di sel grid ini? |
| **Jenis masalah** | Klasifikasi biner, data tidak seimbang (kelas hotspot minoritas) |
| **Unit prediksi** | 1 sel grid 0,5° (±55 km) di daratan Sumatera × 1 hari |
| **Masukan** | Cuaca dan riwayat hotspot sampai hari *t − 1* |
| **Pengguna** | BPBD provinsi, Manggala Agni, dinas kehutanan (prioritas patroli dan kesiapsiagaan) |

> Fokus proyek bukan akurasi tertinggi, melainkan **siklus ML yang reproducible, otomatis, teruji, dan dapat dipantau**.

---

## 🏗️ Arsitektur MLOps

```mermaid
flowchart LR
    subgraph DATA["1 · Data (K1)"]
        A1["NASA FIRMS<br/>hotspot MODIS"]
        A2["NASA POWER<br/>cuaca harian"]
        A3["geoBoundaries<br/>batas provinsi"]
        B["dvc repro<br/>grid · build · validasi pandera"]
        A1 --> B
        A2 --> B
        A3 --> B
    end
    subgraph EXP["2 · Eksperimen (K2–K3)"]
        C["MLflow tracking<br/>≥10 run · 4 algoritma<br/>Optuna nested"]
        D[("Model Registry<br/>@champion<br/>@challenger")]
        C --> D
    end
    subgraph SERVE["3 · Serving (K4)"]
        E["FastAPI di Docker<br/>/predict · /health · /reload"]
        F[("Log prediksi<br/>predictions.jsonl")]
        E --> F
    end
    subgraph MON["4 · Monitoring (K6–K7)"]
        G["Evidently + PSI<br/>laporan drift & F1"]
        H{"Aturan<br/>pemicu?"}
        I["Retraining v2<br/>train + data baru"]
        G --> H
        H -->|"ya"| I
    end
    B --> C
    D -->|"models:/hotspot-karhutla@champion"| E
    F --> G
    I -->|"challenger, promosi bila lolos"| D
```

**CI/CD (K5):** setiap *push* dan *pull request* menjalankan GitHub Actions: lint `ruff`, `pytest` (data, model,
API, monitoring), `docker build`, dan *smoke test* container.

---

## 🧩 Tujuh komponen wajib

| No | Komponen | Implementasi | Lokasi |
|---|---|---|---|
| K1 | Data & versioning | Pipeline DVC (`grid → download → build → validate`), validasi **pandera**, split tetap berbasis tahun, data baru 2022–2023 (≈22%) | `dvc.yaml`, `src/data/` |
| K2 | Experiment tracking | **MLflow**: baseline persistensi, Logistic Regression, Random Forest, LightGBM + **Optuna** (nested runs); parameter, metrik train/val/test, hash data, git commit, confusion matrix & kurva PR | `src/models/train.py` |
| K3 | Model registry | Alias **`@champion`** / **`@challenger`** / `@previous-champion`, API memuat `models:/hotspot-karhutla@champion` | `src/models/registry.py` |
| K4 | Serving & container | **FastAPI** + Pydantic, `GET /health`, `POST /predict`, `POST /reload`, log setiap prediksi; **Docker Compose** (MLflow + API) | `api/`, `Dockerfile`, `docker-compose.yml` |
| K5 | CI/CD & pengujian | **GitHub Actions**: ruff, unit test, model test, API test (422), docker build | `.github/workflows/`, `tests/` |
| K6 | Monitoring | **Evidently** DataDriftPreset + PSI fitur kunci + F1 batch berlabel, keputusan otomatis retraining | `src/monitoring/drift.py` |
| K7 | Re-development | v2 dilatih ulang dengan data 2022, dibandingkan dengan v1 di 2023, dipromosikan hanya bila lolos kriteria | `src/models/retrain.py` |

---

## 📊 Dataset

Dataset dibangun sendiri dari sumber publik dengan script yang reproducible.

| Data | Sumber | Isi | Lisensi |
|---|---|---|---|
| Hotspot MODIS C6.1 | [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) | Titik api Terra & Aqua 2014–2023 (label) | NASA Open Data |
| Cuaca harian | [NASA POWER](https://power.larc.nasa.gov/) (MERRA-2) | Hujan, suhu, kelembapan, angin, kelembapan tanah | Data publik NASA |
| Batas wilayah | [geoBoundaries](https://www.geoboundaries.org/) IDN ADM1 | 10 provinsi Sumatera | CC BY 4.0 |

**Target:** `hotspot = 1` bila ada ≥ 1 deteksi MODIS (confidence ≥ 30, tipe vegetasi) di sel pada hari *t*.

**Fitur (24), seluruhnya dari hari *t − 1* atau sebelumnya:**

| Kelompok | Fitur |
|---|---|
| Cuaca kemarin | `precip_lag1`, `t2m_lag1`, `t2m_max_lag1`, `rh_lag1`, `wind_lag1`, `soil_wet_lag1` |
| Akumulasi kekeringan | `precip_7d`, `precip_30d`, `rh_mean_7d`, `t2m_max_mean_7d`, `soil_wet_mean_7d`, `dry_streak` |
| Riwayat api | `hs_lag1`, `hs_sum_7d`, `hs_sum_30d` (sel sendiri), `hs_nbr_lag1`, `hs_nbr_sum_7d` (8 sel tetangga) |
| Lokasi & musim | `lat`, `lon`, `land_frac`, `province`, `month`, `doy_sin`, `doy_cos` |

> 🔒 **Anti kebocoran label:** *brightness*, *FRP*, dan *confidence* tidak dipakai karena merupakan atribut deteksi
> pada hari yang diprediksi. Hal ini diperiksa otomatis oleh `src/data/validate.py`.

**Split tetap (berbasis waktu, `random_state = 42`):**

| Split | Tahun | Kegunaan |
|---|---|---|
| Train | 2015–2019 | Melatih v1 (memuat tahun kebakaran besar 2015 & 2019); negatif di-*sample* 3 : 1 |
| Validasi | 2020 | Tuning Optuna & pemilihan ambang keputusan |
| Test | 2021 | Evaluasi akhir & syarat masuk `@champion` |
| **Data baru** | **2022–2023 (≈22%)** | Simulasi data produksi: drift (K6) dan retraining (K7); 2023 = El Niño |

Detail lengkap: [`data/README.md`](data/README.md).

---

## 🎯 Metrik & aturan keputusan

Semua ambang ditetapkan **sebelum** eksperimen di [`params.yaml`](params.yaml).

| Keputusan | Aturan |
|---|---|
| Metrik utama | **F1 kelas hotspot**, didukung **recall** dan **PR-AUC**. Akurasi tidak dipakai karena data sangat tidak seimbang. |
| Pemilihan model | PR-AUC validasi tertinggi |
| Ambang keputusan | F1 maksimum di validasi dengan recall ≥ 0,70 |
| Masuk `@champion` | F1 test ≥ 0,50 **dan** recall test ≥ 0,70 |
| Pemicu retraining | PSI fitur kunci > 0,2 **atau** > 30% kolom drift **atau** F1 turun > 5 poin |
| Promosi v2 | F1 2023 naik ≥ 0,02, recall 2023 tidak turun, F1 test 2021 turun ≤ 0,02 |

---

## 🚀 Cara menjalankan

### Opsi A: GitHub Codespaces (tanpa install apa pun)
1. Klik tombol hijau **Code → Codespaces → Create codespace on main**.
2. Di terminal yang terbuka di browser:
   ```bash
   pip install -r requirements.txt
   python -m src.data.sample       # data sintetis untuk mencoba (atau: dvc pull / dvc repro untuk data asli)
   docker compose up -d --build    # MLflow :5000 dan API :8000, buka lewat tab "Ports"
   python -m src.models.train
   ```

### Opsi B: Laptop sendiri
Prasyarat: Python 3.12, Git, Docker Desktop.

```bash
git clone https://github.com/OWNER/mlops-kelompok10-hotspot-karhutla.git
cd mlops-kelompok10-hotspot-karhutla
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

dvc pull                               # ambil data dari remote DVC
# atau bangun ulang dari sumber NASA:  dvc repro

docker compose up -d --build           # MLflow http://localhost:5000 · API http://localhost:8000/docs
python -m src.models.train             # ≥ 10 run MLflow, model terbaik -> @champion
curl -X POST http://localhost:8000/reload
curl http://localhost:8000/health
```

### Contoh request
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "instances": [{
    "lat": 0.75, "lon": 101.75, "land_frac": 1.0, "province": "Riau", "month": 8,
    "doy_sin": -0.6, "doy_cos": -0.8, "precip_lag1": 0.0, "t2m_lag1": 28.4, "t2m_max_lag1": 33.9,
    "rh_lag1": 68.0, "wind_lag1": 2.1, "soil_wet_lag1": 0.45, "precip_7d": 1.2, "precip_30d": 35.0,
    "rh_mean_7d": 70.5, "t2m_max_mean_7d": 33.1, "soil_wet_mean_7d": 0.47, "dry_streak": 9,
    "hs_lag1": 2, "hs_sum_7d": 6, "hs_sum_30d": 11, "hs_nbr_lag1": 4, "hs_nbr_sum_7d": 15
  }]
}'
```
```json
{"model_name": "hotspot-karhutla", "model_version": "1", "threshold": 0.65,
 "predictions": [{"probability": 0.91, "hotspot": 1}]}
```
Input yang tidak valid (misalnya `rh_lag1: 150` atau provinsi di luar Sumatera) ditolak dengan **HTTP 422**.

---

## 🎬 Demo siklus MLOps

| # | Langkah | Perintah / tempat |
|---|---|---|
| 1 | Lihat run, perbandingan metrik, dan model `@champion` | MLflow UI http://localhost:5000 |
| 2 | Prediksi lewat API di Docker | `POST /predict` di http://localhost:8000/docs |
| 3 | Kirim batch data baru dan buat laporan drift | `python scripts/send_batch.py --year 2023`<br/>`python -m src.monitoring.drift --batch 2023` |
| 4 | Retraining, v2 tercatat sebagai `@challenger` | `python -m src.models.retrain` |
| 5 | Promosikan v2 bila lolos, API memuat model baru | `python -m src.models.retrain --promote`<br/>`POST /reload` → `GET /health` |
| 6 | CI hijau pada commit terakhir | Tab **Actions** |

Laporan tersimpan di `reports/`: `drift_<batch>.html` / `.json`, `train_summary.json`, `v1_vs_v2.md`.

---

## 📈 Hasil

> Diisi setelah training dengan data asli (salin dari `reports/v1_vs_v2.md` dan MLflow).

| Metrik | v1 (`@champion` awal) | v2 (retrain + 2022) |
|---|---|---|
| F1 data baru 2023 | – | – |
| Recall data baru 2023 | – | – |
| PR-AUC data baru 2023 | – | – |
| F1 test 2021 | – | – |
| Keputusan promosi | – | – |

<!-- Tambahkan screenshot: ![MLflow runs](reports/img/mlflow_runs.png) -->

---

## 📁 Struktur repositori

```
mlops-kelompok10-hotspot-karhutla/
├── .github/workflows/
│   ├── ci.yml              # lint ruff + pytest + validasi data sampel
│   └── docker.yml          # docker build + smoke test /health
├── api/
│   ├── main.py             # FastAPI: /health, /predict, /reload, log prediksi
│   └── schemas.py          # validasi input (Pydantic)
├── data/
│   ├── raw/                # data mentah (dilacak DVC)
│   ├── processed/          # dataset & split (dilacak DVC)
│   └── README.md           # sumber, lisensi, desain dataset
├── docker/mlflow.Dockerfile
├── scripts/send_batch.py   # simulasi trafik produksi ke API
├── src/
│   ├── data/               # grid, unduh FIRMS & POWER, build fitur, validasi, data sintetis
│   ├── features/           # daftar fitur & preprocessing
│   ├── models/             # train, registry, retrain, evaluasi, baseline
│   └── monitoring/         # drift report & aturan pemicu
├── tests/                  # pytest: data, model, API, monitoring
├── reports/                # laporan drift, ringkasan training, v1 vs v2
├── dvc.yaml · params.yaml
├── Dockerfile · docker-compose.yml
├── requirements.txt · requirements-serve.txt
├── MODEL_CARD.md · TUTORIAL.md
└── README.md
```

---

## 👥 Tim

**Kelompok 10**

| Nama | NIM | GitHub | Tanggung jawab |
|---|---|---|---|
| Tesalonika | _(isi)_ | [@tesaaalh](https://github.com/tesaaalh) | Data & versioning (K1) |
| Aprilia | _(isi)_ | [@aprhtp](https://github.com/aprhtp) | Experiment tracking & registry (K2–K3) |
| Fiodora Alysa | _(isi)_ | [@fiodoraalysa20](https://github.com/fiodoraalysa20) | Serving & Docker (K4) |
| Nurul Izzah Istiqomah | _(isi)_ | [@NurulIzzahIstiqomah](https://github.com/NurulIzzahIstiqomah) | CI/CD, monitoring & retraining (K5–K7) |

**Video demo:** _(tautan YouTube unlisted / Google Drive)_ · **Laporan & slide:** _(tautan)_

---

## 📚 Referensi & atribusi

- NASA FIRMS. *MODIS Collection 6.1 Hotspot / Active Fire Detections MCD14ML*. DOI: 10.5067/FIRMS/MODIS/MCD14ML
- NASA Langley Research Center (LaRC) POWER Project, funded through the NASA Earth Science Applied Science Program.
- Runfola, D. dkk. (2020). *geoBoundaries: A global database of political administrative boundaries*. PLoS ONE 15(4).
- Kreuzberger, D., Kühl, N., & Hirschl, S. (2023). *Machine Learning Operations (MLOps): Overview, Definition, and Architecture*. IEEE Access.
- Dokumentasi: MLflow, DVC, FastAPI, Docker, GitHub Actions, Evidently.

Sebagian kerangka kode disusun dengan bantuan AI assistant (Claude) dan telah ditinjau serta dipahami seluruh anggota kelompok.

<div align="center"><sub>Machine Learning Operations · Sains Data ITERA · 2026</sub></div>
