# Tutorial Kelompok 10: dari ZIP sampai demo

Panduan langkah demi langkah untuk Tesalonika (@tesaaalh), Aprilia (@aprhtp), Fiodora (@fiodoraalysa20),
dan Nurul (@NurulIzzahIstiqomah). Perintah ditulis untuk **Windows PowerShell**, dan versi
macOS/Linux diberikan bila berbeda.

---

## 0. Persiapan (semua anggota, ±30 menit)

1. Install:
   - **Git**: https://git-scm.com/downloads
   - **Python 3.12**: https://www.python.org/downloads/ (Windows: centang *Add python.exe to PATH*)
   - **Docker Desktop**: https://www.docker.com/products/docker-desktop/ (buka sekali sampai statusnya *running*)
   - **VS Code** (disarankan)
2. Atur identitas Git agar commit tercatat atas nama kalian (email = email akun GitHub):
   ```powershell
   git config --global user.name "Nama Kamu"
   git config --global user.email "email-github-kamu@example.com"
   ```
3. Login GitHub dari terminal. Cara termudah: install **GitHub CLI** (https://cli.github.com) lalu
   ```powershell
   gh auth login        # pilih GitHub.com -> HTTPS -> Login with a web browser
   ```

---

## 1. Pemilik repo membuat repositori (1 orang, mis. Aprilia)

1. Buka https://github.com/new
   - Repository name: `mlops-kelompok10-hotspot-karhutla`
   - **Private** (atau Public), dan **jangan** centang *Add a README*, .gitignore, atau license (sudah ada di ZIP).
   - Klik **Create repository**.
2. Undang anggota: **Settings → Collaborators → Add people**, lalu masukkan satu per satu:
   `tesaaalh`, `fiodoraalysa20`, `NurulIzzahIstiqomah` (dan `aprhtp` bila pemiliknya bukan Aprilia).
   Bila repo **private**, undang juga **dosen** (username GitHub dosen).
3. Anggota yang diundang membuka email atau https://github.com/notifications, lalu klik **Accept invitation**.

---

## 2. Unggah kerangka awal (pemilik repo)

Supaya riwayat commit menunjukkan kontribusi **setiap** anggota (dinilai dosen), kode **tidak**
di-push sekaligus oleh satu orang. Pemilik hanya mengunggah kerangka, lalu tiap anggota memasukkan
bagiannya lewat Pull Request (langkah 4).

1. Ekstrak `mlops-kelompok10-hotspot-karhutla.zip`, misalnya ke `D:\kuliah\` (simpan juga salinan ZIP-nya,
   karena anggota lain mengambil file dari sana).
2. Di folder hasil ekstrak, buat folder kerja baru `repo` berisi **hanya** file kerangka berikut:
   ```
   README.md  TUTORIAL.md  .gitignore  pyproject.toml  params.yaml
   requirements.txt  requirements-serve.txt
   src/__init__.py  src/data/__init__.py  src/data/config.py
   src/features/  (seluruh folder)
   data/raw/.gitkeep  data/processed/.gitkeep  reports/.gitkeep  logs/.gitkeep
   ```
3. Di folder `repo` itu:
   ```powershell
   git init -b main
   git add .
   git commit -m "chore: kerangka proyek, params, dan daftar fitur"
   git remote add origin https://github.com/<username-pemilik>/mlops-kelompok10-hotspot-karhutla.git
   git push -u origin main
   ```
4. Ganti `OWNER` di badge README dengan username pemilik, lalu commit dan push lagi.

---

## 3. Semua anggota: clone dan siapkan lingkungan

```powershell
git clone https://github.com/<username-pemilik>/mlops-kelompok10-hotspot-karhutla.git
cd mlops-kelompok10-hotspot-karhutla
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
Bila PowerShell menolak menjalankan `Activate.ps1`, jalankan sekali:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

---

## 4. Tiap anggota memasukkan bagiannya lewat Pull Request

Lakukan **berurutan**, karena tiap PR bergantung pada PR sebelumnya. Salin file dari ZIP ke folder repo kalian
dengan path yang sama.

| Urutan | Branch | Oleh | File dari ZIP |
|---|---|---|---|
| 1 | `feat/data` | Tesalonika | `src/data/` (sisanya), `dvc.yaml`, `data/README.md`, `.env.example`, `tests/conftest.py`, `tests/test_dataset.py`, `.github/workflows/ci.yml` |
| 2 | `feat/model` | Aprilia | folder `src/models/` **kecuali** `retrain.py`, dan `tests/test_model.py` |
| 3 | `feat/api` | Fiodora | `api/`, `Dockerfile`, `.dockerignore`, `docker/`, `docker-compose.yml`, `scripts/send_batch.py`, `.github/workflows/docker.yml`, `tests/test_api.py` |
| 4 | `feat/monitoring` | Nurul | `src/monitoring/`, `src/models/retrain.py`, `tests/test_monitoring.py`, `MODEL_CARD.md` |

Langkah untuk setiap PR (contoh untuk Tesalonika):
```powershell
git checkout main
git pull
git checkout -b feat/data
# salin file bagianmu dari ZIP ke sini
ruff check .
pytest -q
git add .
git commit -m "feat(data): pipeline FIRMS + POWER, validasi pandera, DVC"
git push -u origin feat/data
```
Lalu buka GitHub. Akan muncul tombol **Compare & pull request**: tulis deskripsi singkat, pilih satu anggota
sebagai **Reviewer**, lalu klik **Create pull request**. Tunggu CI di tab **Checks** hijau, reviewer klik
**Approve**, kemudian **Merge**.

Pecah juga menjadi beberapa commit kecil (misalnya satu commit per file atau fitur), jangan satu commit besar.
Sesudah keempat PR masuk, lanjutkan kerja harian dengan pola yang sama (lihat langkah 9).

### Lindungi branch main (pemilik, setelah PR 1 masuk)
**Settings → Branches → Add branch ruleset** (atau *Add rule*) untuk `main`:
- centang *Require a pull request before merging* dan *Require approvals: 1*
- centang *Require status checks to pass*, lalu pilih `lint-test` (dan `build` setelah PR 3)

---

## 5. Data: DVC (Tesalonika, setelah PR 1)

### 5a. Coba dulu dengan data sintetis (opsional, 1 menit)
```powershell
python -m src.data.sample
python -m src.data.validate
```
Data ini **palsu**, hanya untuk memastikan pipeline jalan. Jangan dipakai untuk laporan.

### 5b. Bangun data asli
```powershell
dvc init
dvc repro            # grid -> unduh FIRMS -> unduh POWER (±15–30 menit, ada cache) -> build -> validasi
git add dvc.lock .dvc
git commit -m "data: dataset hotspot Sumatera 2015-2023 (dvc)"
```
Bila unduhan FIRMS gagal: daftar MAP_KEY gratis di https://firms.modaps.eosdis.nasa.gov/api/map_key/,
salin `.env.example` menjadi `.env`, isi key-nya, lalu jalankan:
```powershell
$env:FIRMS_MAP_KEY = "isi_key_kamu"     # macOS/Linux: export FIRMS_MAP_KEY=isi_key_kamu
dvc repro
```
**Jangan pernah commit `.env`.** File itu sudah ada di `.gitignore`.

### 5c. Remote DVC agar anggota lain bisa `dvc pull`
**Pilihan A, Google Drive** (sesuai ketentuan dosen):
1. Buat folder di Google Drive, misalnya `dvc-kelompok10`, lalu bagikan ke ketiga anggota lain sebagai Editor.
2. Buka folder itu. ID-nya adalah bagian URL setelah `/folders/`.
3. ```powershell
   dvc remote add -d gdrive gdrive://<ID_FOLDER>
   git add .dvc/config
   git commit -m "dvc: remote google drive"
   git push
   dvc push           # browser terbuka untuk login Google pertama kali
   ```
   Bila Google menolak login ("This app is blocked"), ikuti panduan membuat OAuth client sendiri:
   https://dvc.org/doc/user-guide/data-management/remote-storage/google-drive
   (simpan client secret dengan `dvc remote modify --local ...` supaya tidak ikut ter-commit).

**Pilihan B, folder lokal atau flashdisk** (paling mudah untuk demo):
```powershell
dvc remote add -d lokal D:\dvc-storage
dvc push
```
Anggota lain cukup menjalankan `git pull`, lalu `dvc pull`.

---

## 6. MLflow, training, dan registry (Aprilia, setelah PR 2 dan 3)

```powershell
docker compose up -d --build        # MLflow di http://localhost:5000, API di http://localhost:8000/docs
python -m src.models.train          # 7 kandidat + 15 trial Optuna = >= 22 run MLflow
python -m src.models.registry show  # cek @champion / @challenger
```
- Model terbaik (val PR-AUC) menjadi **@champion** bila lolos ambang di `params.yaml -> promotion`. Bila tidak lolos,
  model menjadi @challenger. Diskusikan hasilnya, lalu promosikan manual bila disepakati:
  `python -m src.models.registry promote --version <nomor>`.
- Beri tahu API agar memuat champion: buka http://localhost:8000/docs, jalankan **POST /reload**, lalu **GET /health**.
- Ambil screenshot MLflow UI (daftar run, *Compare*, tab *Models*) untuk README dan laporan.

---

## 7. Monitoring dan retraining (Nurul, setelah PR 4)

```powershell
python scripts/send_batch.py --year 2023 --n 2000     # simulasi data produksi -> logs/predictions.jsonl
python -m src.monitoring.drift --batch 2023           # reports/drift_2023.html + .json
python -m src.monitoring.drift --batch logs           # drift dari log API
python -m src.models.retrain                          # v2 -> @challenger, reports/v1_vs_v2.md
python -m src.models.retrain --promote                # v2 -> @champion hanya bila lolos kriteria
```
Buka `reports/drift_2023.html` di browser. File `.json` berisi keputusan `"retrain": true/false` beserta alasannya.
Salin tabel `reports/v1_vs_v2.md` ke README bagian **Hasil**.

---

## 8. Gladi demo (semua, Minggu 15)

1. `docker compose up -d`, lalu buka MLflow http://localhost:5000: tunjukkan run, perbandingan metrik, dan @champion.
2. http://localhost:8000/docs: jalankan **POST /predict** dengan contoh bawaan.
3. `python scripts/send_batch.py --year 2023`, lalu `python -m src.monitoring.drift --batch 2023` dan buka laporan HTML.
4. `python -m src.models.retrain`: v2 muncul di MLflow sebagai @challenger.
5. `python -m src.models.retrain --promote` (atau `registry promote`), lalu **POST /reload** dan **GET /health** (versi berubah).
6. Tab **Actions** di GitHub: commit terakhir hijau.

Rekam layar demo ini (5–7 menit) sebagai cadangan.

---

## 9. Alur kerja harian

- **Issues**: buat satu issue per pekerjaan (mis. "K6: laporan drift per provinsi"), assign ke orangnya, dan
  pakai tab **Projects** (papan Todo / In progress / Done).
- **Branch per fitur**: `feat/...`, `fix/...`, `docs/...`, jangan commit langsung ke `main`.
- **Commit kecil dan sering**, dengan pesan jelas (`feat(api): validasi bulan 1-12`).
- **PR wajib lolos CI** dan di-review minimal satu anggota lain.
- Sebelum mulai kerja: `git checkout main`, `git pull`, `dvc pull`.
- Data, model, dan `.env` **tidak** masuk Git (sudah diatur `.gitignore`); data lewat DVC, model lewat MLflow.

| Minggu | Target |
|---|---|
| 13 | Proposal M1, repo dan 4 PR kerangka masuk, `dvc repro` data asli |
| 14 (M2) | K1–K4 jalan: data ter-versi, run MLflow, model @champion, API di Docker |
| 15 (M3) | K5–K7 lengkap, README hasil v1 vs v2, laporan, slide, video, release `v1.0` |

**Release akhir** (sebelum batas waktu): GitHub, **Releases → Draft a new release**, tag `v1.0`, lalu **Publish**.

---

## 10. Masalah umum

| Gejala | Solusi |
|---|---|
| `pip install` gagal di Windows | Pastikan Python **3.12** (`python --version`), lalu `python -m pip install --upgrade pip` |
| `docker compose` error "daemon not running" | Buka Docker Desktop dan tunggu sampai *running* |
| `/health` menampilkan `no_model` | Belum ada @champion: latih model, promosikan, lalu **POST /reload** |
| `Connection refused localhost:5000` saat train | `docker compose up -d` belum jalan |
| `dvc pull` minta login | Login Google akun yang diberi akses ke folder remote |
| CI merah di `ruff` | Jalankan `ruff check . --fix` secara lokal, lalu commit |
| Model gagal dimuat di API | Versi library harus sama: training memakai `requirements.txt` yang sama dengan Docker |
