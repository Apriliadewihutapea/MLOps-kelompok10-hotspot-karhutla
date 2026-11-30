## 📌 Latar belakang

Kebakaran hutan dan lahan (karhutla) hampir setiap tahun terjadi di Pulau Sumatera—terutama di Riau, Jambi, dan Sumatera Selatan—saat musim kering dan tahun **El Niño** seperti **2015, 2019, dan 2023**. Dampaknya mencakup kerusakan ekosistem, kabut asap lintas batas, gangguan kesehatan, hingga kerugian ekonomi. Instansi seperti **BPBD, Manggala Agni, dan dinas kehutanan** membutuhkan peringatan dini untuk memprioritaskan wilayah patroli dan pencegahan sebelum api meluas.

Pemantauan hotspot oleh satelit hanya mendeteksi kejadian yang sudah berlangsung. Melalui pendekatan *machine learning*, sistem ini **memprediksi risiko kemunculan hotspot pada hari berikutnya (*t*)** berdasarkan kondisi cuaca dan riwayat api hingga hari sebelumnya (*t − 1*). Namun, model yang hanya dilatih sekali akan mengalami penurunan performa ketika pola iklim bergeser. Oleh karena itu, repositori ini tidak hanya membangun model prediktif, tetapi juga mengelola seluruh siklus hidupnya secara otomatis melalui praktik **MLOps**: *data versioning*, pelacakan eksperimen, *model registry*, *serving* API dalam *container*, CI/CD, pemantauan *data drift*, hingga *retraining* dan promosi model secara terkendali.

| | |
|---|---|
| **Pertanyaan** | Apakah besok (hari *t*) muncul ≥ 1 hotspot di sel grid ini? |
| **Jenis masalah** | Klasifikasi biner, data tidak seimbang (kelas hotspot minoritas) |
| **Unit prediksi** | 1 sel grid 0,5° (±55 km) di daratan Sumatera × 1 hari |
| **Masukan** | Cuaca harian NASA POWER dan riwayat hotspot sampai hari *t − 1* |
| **Pengguna** | BPBD provinsi, Manggala Agni, dinas kehutanan (prioritas patroli dan pencegahan) |

> Fokus proyek bukan sekadar akurasi tertinggi, melainkan **siklus hidup ML yang *reproducible*, otomatis, teruji, dan adaptif terhadap perubahan pola iklim (*data drift*)**.