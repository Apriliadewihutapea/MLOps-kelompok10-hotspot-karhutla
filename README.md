<!-- Ganti semua "OWNER" di file ini dengan username GitHub pemilik repo (Ctrl+F → OWNER). -->

<div align="center">

# 🔥 Prediksi Kemunculan Hotspot Karhutla Sumatera

**Pengembangan Sistem Prediksi Kemunculan Hotspot Kebakaran Hutan dan Lahan di Pulau Sumatera Menggunakan Machine Learning dengan Implementasi MLOps dan Pemantauan Data Drift**

[![CI](https://github.com/OWNER/mlops-kelompok10-hotspot-karhutla/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/mlops-kelompok10-hotspot-karhutla/actions/workflows/ci.yml)
[![Docker](https://github.com/OWNER/mlops-kelompok10-hotspot-karhutla/actions/workflows/docker.yml/badge.svg)](https://github.com/OWNER/mlops-kelompok10-hotspot-karhutla/actions/workflows/docker.yml)
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-tracking%20%2B%20registry-0194E2?logo=mlflow&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-data%20versioning-13ADC7?logo=dvc&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-serving-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)
![Evidently](https://img.shields.io/badge/Evidently-drift%20monitoring-ED0400)

Proyek Akhir **Machine Learning Operations (MLOps)** · Program Studi Sains Data · Institut Teknologi Sumatera (ITERA)  
**Kelompok 10**

</div>

---

## 👥 Identitas Kelompok 10

| No | Nama Lengkap | NIM | GitHub | Peran & Tanggung Jawab |
|----|--------------|-----|--------|------------------------|
| 1 | Tesalonika Hutajulu | 123450033 | [`@tesaaalh`](https://github.com/tesaaalh) | Data dan pipeline: grid, unduh FIRMS dan POWER, build dataset, validasi Pandera, DVC, `ci.yml`, tes dataset (`feat/data`) |
| 2 | Aprilia | 123450040 | [`@aprhtp`](https://github.com/aprhtp) | Pemilik repo, pemodelan: baseline dan 3 model, Optuna, MLflow, registry `@champion`, evaluasi, tes model (`feat/model`) |
| 3 | Fiodora Alysa Juandi | 123450051 | [`@fiodoraalysa20`](https://github.com/fiodoraalysa20) | API dan deployment: FastAPI, Dockerfile, Docker Compose, `send_batch.py`, `docker.yml`, tes API (`feat/api`) |
| 4 | Nurul Izzah Istiqomah | 123450054 | [`@NurulIzzahIstiqomah`](https://github.com/NurulIzzahIstiqomah) | Monitoring dan retraining: laporan drift, retraining v1 vs v2, `MODEL_CARD.md`, tes monitoring (`feat/monitoring`) |

---

## 📌 1. Latar Belakang & Pengguna Model

Kebakaran hutan dan lahan (karhutla) hampir setiap tahun terjadi di Pulau Sumatera—terutama di Riau, Jambi, dan Sumatera Selatan—saat musim kering dan tahun **El Niño** seperti **2015, 2019, dan 2023**. Dampaknya mencakup kerusakan ekosistem, kabut asap lintas batas, gangguan kesehatan, dan kerugian ekonomi.

Pemantauan hotspot oleh satelit hanya menunjukkan kejadian yang sudah berlangsung. Melalui pendekatan *machine learning*, sistem ini **memprediksi risiko kemunculan hotspot pada hari berikutnya (*t*)** berdasarkan kondisi cuaca dan riwayat api hingga hari sebelumnya (*t − 1*). Karena model yang hanya dilatih sekali akan menurun kinerjanya ketika pola iklim berubah, proyek ini mengelola seluruh siklus hidup model melalui praktik **MLOps** secara *end-to-end*.

| Aspek | Keterangan |
|---|---|
| **Pertanyaan Prediksi** | Apakah besok (hari *t*) muncul ≥ 1 hotspot di sel grid ini? |
| **Jenis Masalah** | Klasifikasi biner dengan data tidak seimbang (*imbalanced data*, kelas hotspot minoritas) |
| **Unit Prediksi** | 1 sel grid spasial 0,5° (±55 km × 55 km) di daratan Sumatera × 1 hari |
| **Masukan Model** | Cuaca harian NASA POWER dan riwayat hotspot sampai hari *t − 1* |
| **Pengguna Model** | **BPBD Provinsi, Manggala Agni, dan Dinas Kehutanan** sebagai alat bantu penentuan prioritas patroli dan pencegahan dini |

> Fokus proyek ini bukan sekadar mengejar akurasi tertinggi, melainkan membangun **siklus hidup ML yang *reproducible*, otomatis, teruji, dan adaptif terhadap *data drift***.

---

## ❓ 2. Rumusan Masalah & Tujuan

### Rumusan Masalah
1. Bagaimana memprediksi kemunculan minimal satu hotspot pada hari berikutnya di setiap sel grid daratan Pulau Sumatera?
2. Bagaimana membangun *pipeline* data, pelatihan, dan penyajian model yang dapat diulang (*reproducible*) dan dilacak?
3. Bagaimana mendeteksi *data drift* serta menentukan kapan model perlu dilatih ulang (*retraining*) dan dipromosikan secara objektif?

### Tujuan
- Membangun model klasifikasi biner prediksi hotspot harian pada grid 0,5° di Pulau Sumatera.
- Menerapkan siklus MLOps: *data versioning*, pelacakan eksperimen, *model registry*, *serving* API, *monitoring*, *retraining*, dan CI/CD.
- Menetapkan kriteria pemicu *retraining* dan aturan promosi model sejak awal sebelum eksperimen dijalankan.

---

## 📊 3. Dataset & Rencana Simulasi Data Baru

Dataset dibangun secara mandiri dan *reproducible* dari tiga sumber data publik (detail skema di [`data/README.md`](data/README.md)):

| Komponen Data | Sumber | Cakupan & Isi | Lisensi |
|---|---|---|---|
| **Hotspot MODIS C6.1** | [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) | Deteksi titik api satelit Terra & Aqua tahun 2014–2023 (sebagai label & fitur riwayat api) | NASA Open Data |
| **Cuaca Harian** | [NASA POWER](https://power.larc.nasa.gov/) (MERRA-2) | Curah hujan, suhu rata-rata & maksimum, kelembapan relatif, kecepatan angin, kelembapan tanah | Data Publik NASA |
| **Batas Wilayah** | [geoBoundaries](https://www.geoboundaries.org/) IDN ADM1 | Poligon administratif 10 provinsi di Pulau Sumatera | CC BY 4.0 |

### Ukuran & Struktur Dataset
- **Dimensi Spasio-Temporal:** ±156 sel grid daratan 0,5° di Pulau Sumatera × 3.287 hari (1 Januari 2015 – 31 Desember 2023), menghasilkan total **±512.000 baris observasi** (*cell-days*) sebelum *sampling*.
- **Target (`hotspot`):** Bernilai `1` jika terdapat ≥ 1 deteksi MODIS C6.1 (`confidence ≥ 30`, tipe vegetasi) pada sel grid di hari *t*, dan `0` jika tidak ada.
- **Fitur (24 fitur, seluruhnya dari hari *t − 1* atau sebelumnya):**

| Kelompok Fitur | Daftar Fitur |
|---|---|
| Cuaca kemarin (*t − 1*) | `precip_lag1`, `t2m_lag1`, `t2m_max_lag1`, `rh_lag1`, `wind_lag1`, `soil_wet_lag1` |
| Akumulasi kekeringan | `precip_7d`, `precip_30d`, `rh_mean_7d`, `t2m_max_mean_7d`, `soil_wet_mean_7d`, `dry_streak` |
| Riwayat api lokal & tetangga | `hs_lag1`, `hs_sum_7d`, `hs_sum_30d` (sel sendiri), `hs_nbr_lag1`, `hs_nbr_sum_7d` (8 sel tetangga) |
| Lokasi & musiman | `lat`, `lon`, `land_frac`, `province`, `month`, `doy_sin`, `doy_cos` |

> 🔒 **Pencegahan Kebocoran Data (*Data Leakage*):** Atribut deteksi satelit pada hari prediksi (*brightness*, *FRP*, *confidence*) tidak digunakan dan diverifikasi otomatis melalui skema **Pandera** di `src/data/validate.py`.

### Pembagian Data & Rencana Simulasi Data Baru (`random_state = 42`)
Data dipisah berdasarkan tahun untuk menjaga urutan kronologis dan mencegah kebocoran waktu:

| Split | Periode Tahun | Proporsi | Kegunaan & Skenario |
|---|---|---|---|
| **Train** | 2015–2019 | ~55% | Melatih model **v1** (mencakup tahun El Niño ekstrem 2015 & 2019); menggunakan *negative sampling* rasio **3 : 1** untuk mengatasi ketimpangan kelas |
| **Validasi** | 2020 | ~11% | Penyetelan hiperparameter Optuna & pemilihan ambang keputusan (*threshold*) |
| **Test** | 2021 | ~11% | Evaluasi akhir model v1 & syarat kelayakan masuk `@champion` |
| **Data Baru (Produksi)** | **2022–2023** | **~22%** | **Simulasi data produksi:** tahun **2022** (La Niña/basah) digunakan untuk pemantauan *drift* dan bahan *retraining* model **v2**, sedangkan tahun **2023** (El Niño/kering) digunakan sebagai uji pergeseran distribusi (*drift*) dan evaluasi promosi v2 |

---

## 🎯 4. Metrik Evaluasi Utama & Ambang Promosi Model

Karena kelas positif (kemunculan hotspot) merupakan kelas minoritas, **akurasi tidak digunakan**. Metrik utama yang digunakan adalah **F1-score kelas hotspot**, didukung oleh **Recall** dan **PR-AUC**. Seluruh aturan ambang ditetapkan di [`params.yaml`](params.yaml) sebelum eksperimen dijalankan:

| Tahap Keputusan | Metrik & Ambang Minimum |
|---|---|
| **Pemilihan Kandidat Model** | **PR-AUC** tertinggi pada data validasi (2020) |
| **Penentuan Ambang (*Threshold*)** | Nilai yang memaksimalkan **F1** pada data validasi dengan syarat **Recall ≥ 0,70** |
| **Syarat Masuk `@champion` (Model v1)** | **F1 uji (2021) ≥ 0,50** dan **Recall uji (2021) ≥ 0,70** |
| **Pemicu *Retraining* Otomatis** | **PSI** fitur kunci > **0,20**, **atau** > **30%** kolom mengalami *drift*, **atau** skor **F1** turun > **0,05** |
| **Syarat Promosi Model v2 (`@challenger` → `@champion`)** | **F1 data baru 2023 naik ≥ 0,02** dibanding v1, **Recall 2023 tidak turun**, dan **F1 uji 2021 turun ≤ 0,02** |

---

## 🏗️ 5. Arsitektur Pipeline & Komponen MLOps

Kandidat model yang dibandingkan adalah **Baseline Persistensi**, **Logistic Regression**, **Random Forest**, dan **LightGBM** dengan optimasi hiperparameter **Optuna**.

```mermaid
flowchart LR
    subgraph DATA["1 · Data & Versioning (K1)"]
        A1["NASA FIRMS<br/>Hotspot MODIS"]
        A2["NASA POWER<br/>Cuaca Harian"]
        A3["geoBoundaries<br/>Batas Provinsi"]
        B["dvc repro<br/>grid · build · validasi Pandera"]
        A1 --> B
        A2 --> B
        A3 --> B
    end
    subgraph EXP["2 · Eksperimen & Registry (K2–K3)"]
        C["MLflow Tracking<br/>≥10 run · 4 algoritma<br/>Optuna nested runs"]
        D[("MLflow Model Registry<br/>@champion<br/>@challenger")]
        C --> D
    end
    subgraph SERVE["3 · Serving API (K4)"]
        E["FastAPI di Docker<br/>/predict · /health · /reload"]
        F[("Log Prediksi<br/>predictions.jsonl")]
        E --> F
    end
    subgraph MON["4 · Monitoring & Retraining (K6–K7)"]
        G["Evidently + PSI<br/>Laporan Drift & F1"]
        H{"Lolos Kriteria<br/>Pemicu?"}
        I["Retraining v2<br/>Data Latih + 2022"]
        G --> H
        H -->|"Ya"| I
    end
    B --> C
    D -->|"models:/hotspot-karhutla@champion"| E
    F --> G
    I -->|"Evaluasi di 2023 & promosi"| D
