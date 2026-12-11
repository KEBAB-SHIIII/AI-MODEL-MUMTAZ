# Mumtaz Bimbel — AI Service (`AI-MODEL-MUMTAZ`)

Layanan REST API AI berbasis **FastAPI** untuk proyek Capstone **Mumtaz Attendance & Learning Progress System** (Tim **A26-CS035** — UMKM **Bimbel Mumtaz Sampit**).

**Daftar Isi:**

1. [Permasalahan yang Diselesaikan Model AI](#1-permasalahan-yang-diselesaikan-model-ai)
2. [Sumber Data, Dataset, API, dan Library](#2-sumber-data-dataset-api-dan-library)
3. [Perbandingan Model dan Alasan Pemilihan Model Terbaik](#3-perbandingan-model-dan-alasan-pemilihan-model-terbaik)
4. [Pemeriksaan & Penanganan Keseimbangan Kelas Data](#4-pemeriksaan--penanganan-keseimbangan-kelas-data)
5. [Pengujian Model pada Data Uji Terpisah (Holdout Test Set)](#5-pengujian-model-pada-data-uji-terpisah-holdout-test-set)
6. [Struktur Direktori & Lokasi Bukti](#6-struktur-direktori--lokasi-bukti)

---

## 1. Permasalahan yang Diselesaikan Model AI

Bimbel Mumtaz Sampit merupakan bimbingan belajar privat _home-visit_ yang sebelumnya mencatat absensi tutor melalui Google Form/Sheets secara manual. Proses rekapitulasi absensi dan perhitungan honor memakan waktu **2–3 hari** (dan pernah terlambat hingga tanggal 8) akibat inkonsistensi data absensi, sementara orang tua belum memiliki ringkasan perkembangan belajar anak yang mudah dipahami.

Layanan AI ini dibangun untuk menyelesaikan **2 permasalahan utama**:

1. **Validasi & Deteksi Anomali Absensi Tutor (`POST /v1/anomaly/analyze`)**
   - **Masalah:** Data absensi tutor rawan memuat entri **duplikat**, **durasi tidak wajar** (`< 30` atau `> 180` menit), **jam mulai di luar operasional** (`< 07:00` atau `> 21:00` WIB), serta **jadwal bentrok** (_overlap_). Jika lolos ke rekap, perhitungan _payroll_ tutor dan _billing_ orang tua menjadi keliru.
   - **Solusi Model AI:** Klasifikasi otomatis setiap sesi absensi ke dalam 3 kelas prioritas (`rejected` > `needs_revision` > `valid`) menggunakan model **LightGBM** lokal (19 fitur numerik) + _guardrail_ deterministik, sehingga hanya sesi `valid` yang langsung masuk ke perhitungan gaji dan tagihan.

2. **Ringkasan Perkembangan Belajar untuk Orang Tua (`POST /v1/learning-summary/summarize`)**
   - **Masalah:** Catatan pertemuan dari tutor sering ditulis singkat, beragam gaya bahasa/singkatan, dan belum terangkum menjadi informasi yang jelas bagi orang tua.
   - **Solusi Model AI:** Pemanfaatan **Generative AI (Google Gemini API)** dengan _Structured Output_ dan kebijakan **Zero-PII** untuk menghasilkan **fokus latihan per sesi** (`scope: "session"`) dan **ringkasan perkembangan bulanan** (`scope: "monthly"`) dalam Bahasa Indonesia yang ringkas dan ramah orang tua.

---

## 2. Sumber Data, Dataset, API, dan Library

Berikut daftar sumber seluruh data, API, dan library yang digunakan pada layanan AI ini:

### 2.1 Sumber Data & Dataset

| No  | Item                             | Sumber                                                                          | Keterangan Penggunaan                                                                                                                                                                          |
| :-: | :------------------------------- | :------------------------------------------------------------------------------ | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|  1  | Data primer absensi UMKM         | **UMKM Bimbel Mumtaz Sampit** (dibersihkan & dianonimkan oleh tim Data Science) | `4.760` baris riwayat absensi riil tanpa data identitas pribadi (hanya UUID teranonimkan, tanggal, jam, durasi).                                                                               |
|  2  | Data skenario anomali sintetis   | Dibuat oleh **tim Data Science & AI** (Tim A26-CS035)                           | `2.797` baris skenario anomali (duplikat persis, duplikat samar, durasi pendek/panjang, mulai pagi/malam, bentrok jadwal, dan kasus tepi), diberi tanda `is_synthetic=1` dan kolom `scenario`. |
|  3  | Dataset latih & uji gabungan     | [`dataset/sessions_with_synthetic.csv`](dataset/sessions_with_synthetic.csv)    | Gabungan data primer + sintetis berjumlah **7.557 baris** (distribusi kelas: `valid` 60%, `needs_revision` 20%, `rejected` 20%).                                                               |
|  4  | Data uji catatan belajar (GenAI) | Simulasi/sintetis **tim Data Science & AI** (Tim A26-CS035)                     | Digunakan untuk perancangan prompt dan pengujian endpoint ringkasan belajar karena catatan tertulis historis sebelumnya belum tersedia di UMKM.                                                |

### 2.2 API Eksternal (Proprietary)

| No  | Layanan API           | Provider                       | Model & Konfigurasi                                                                                                                                         |
| :-: | :-------------------- | :----------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------- |
|  1  | **Google Gemini API** | Google AI (`google-genai` SDK) | Model utama `gemini-3.5-flash-lite` (_Structured Output_ JSON, `temperature=0.25`) dengan _fallback_ otomatis ke `gemini-3.6-flash` dan `gemini-3.5-flash`. |

### 2.3 Library & Tools

| No  | Kategori                         | Library / Tool                                          | Versi / Sumber                                                                                                          |
| :-: | :------------------------------- | :------------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------------- |
|  1  | Runtime & REST API               | `Python`, `FastAPI`, `Uvicorn`, `Pydantic`              | Python `3.12`, `fastapi==0.162.2`, `uvicorn[standard]==0.54.0`, `pydantic==2.14.3`                                      |
|  2  | Machine Learning & Data          | `LightGBM`, `Scikit-learn`, `Pandas`, `NumPy`, `Joblib` | `lightgbm==4.7.0`, `scikit-learn==1.6.1`, `pandas==3.1.1`, `numpy==2.5.5`, `joblib==1.6.0`                              |
|  3  | Generative AI & Config           | `google-genai`, `python-dotenv`                         | `google-genai==3.6.1`, `python-dotenv==1.2.4`                                                                           |
|  4  | Pengujian & Container            | `Pytest`, `HTTPX`, `Docker`, `Docker Compose`           | `pytest==9.2.0`, `httpx==0.28.1`                                                                                        |
|  5  | Eksperimen Notebook _(training)_ | `XGBoost`, `Matplotlib`, `Seaborn`                      | Digunakan pada [`dataset/MumtazModel.ipynb`](dataset/MumtazModel.ipynb) untuk pembandingan model & visualisasi evaluasi |

Seluruh dependensi layanan produksi tercatat di [`requirements.txt`](requirements.txt).

---

## 3. Perbandingan Model dan Alasan Pemilihan Model Terbaik

### 3.1 Strategi Pembagian Data & Metrik

1. **Fitur Input:** 19 fitur numerik hasil _feature engineering_ (durasi, jam mulai, duplikasi, kepadatan harian, bentrok jadwal, dan konteks historis ±30 hari). Kolom `id`, `is_synthetic`, dan `scenario` dikecualikan untuk mencegah _data leakage_.
2. **Pembagian Data (_Stratified Split_ 70% / 15% / 15%, `random_state=42`):**
   - **Train Set:** `5.289` baris (70%)
   - **Validation Set:** `1.134` baris (15%)
   - **Test Set:** `1.134` baris (15%)
3. **Metrik Evaluasi:** Waktu Latih (detik), _Accuracy_, dan _Macro F1-Score_ pada _Validation Set_ dan _Test Set_ yang sama.

### 3.2 Tabel Perbandingan 3 Kandidat Model

| No  | Model                          |   Waktu Latih   | Val Accuracy | Val Macro F1 | Test Accuracy | Test Macro F1 | Keputusan                                 |
| :-: | :----------------------------- | :-------------: | :----------: | :----------: | :-----------: | :-----------: | :---------------------------------------- |
|  1  | Random Forest (`scikit-learn`) |   `0,459 dtk`   |   `99,91%`   |   `0,9990`   |   `99,91%`    |   `0,9990`    | Baseline (1 error di Test Set)            |
|  2  | XGBoost (`xgboost`)            |   `0,793 dtk`   |   `99,91%`   |   `0,9990`   |   `100,00%`   |   `1,0000`    | Akurasi setara, waktu latih paling lambat |
|  3  | **LightGBM (`lightgbm`)**      | **`0,383 dtk`** | **`99,91%`** | **`0,9990`** | **`100,00%`** | **`1,0000`**  | **Dipilih (Model Produksi)**              |

### 3.3 Alasan Pemilihan Model Terbaik (**LightGBM**)

1. **Performa Uji Sempurna (0 Kesalahan):** Pada _Test Set_ (`1.134` baris terpisah), LightGBM mencapai _Precision_ `1,0000`, _Recall_ `1,0000`, dan _Macro F1_ `1,0000` untuk seluruh kelas (`valid`, `needs_revision`, `rejected`), lebih baik dibanding baseline Random Forest (`99,91%`).
2. **Waktu Pelatihan Tercepat:** LightGBM selesai dilatih dalam `0,383 detik` — lebih cepat dibanding Random Forest (`0,459 detik`) dan lebih dari 2× lebih cepat dibanding XGBoost (`0,793 detik`).
3. **Ringan & Praktis untuk Serving FastAPI:** Ukuran artefak model hanya `1,1 MB` ([`artifacts/anomaly_model.pkl`](artifacts/anomaly_model.pkl)), langsung mendukung output label string tanpa _label encoder_ tambahan, dan berjalan lokal dalam hitungan milidetik.
4. **Didukung Guardrail Deterministik:** Dipadukan dengan [`app/guardrail.py`](app/guardrail.py) untuk menutup celah batas diskretisasi pohon keputusan (misalnya durasi `181` menit) dan mendukung perubahan ambang batas konfigurasi dari Backend tanpa perlu _retrain_.

Detail proses pelatihan, _Classification Report_, _Confusion Matrix 3×3_, dan _Feature Importance_ tersedia di [`dataset/MumtazModel.ipynb`](dataset/MumtazModel.ipynb) dan [`artifacts/feature_metadata.json`](artifacts/feature_metadata.json).

---

## 4. Pemeriksaan & Penanganan Keseimbangan Kelas Data

### 4.1 Hasil Pemeriksaan Awal (Data Riil UMKM)

Data absensi primer dari UMKM (`4.760` baris) menunjukkan **ketidakseimbangan kelas ekstrem** (_class imbalance_), di mana kelas anomali `rejected` berada di bawah `1%`:

| No  | Kelas (`validity`) | Data Riil Awal (`4.760` baris) | Persentase Awal | Setelah Penanganan (`7.557` baris) | Persentase Akhir |
| :-: | :----------------- | :----------------------------: | :-------------: | :--------------------------------: | :--------------: |
|  1  | `valid`            |            `4.434`             |    `93,15%`     |              `4.534`               |     `60,00%`     |
|  2  | `needs_revision`   |             `287`              |     `6,03%`     |              `1.511`               |     `20,00%`     |
|  3  | `rejected`         |              `39`              |     `0,82%`     |              `1.512`               |     `20,00%`     |

### 4.2 Penanganan Ketidakseimbangan Kelas

1. **Injeksi Skenario Anomali Sintetis (`2.797` baris):** Bersama tim Data Science, dataset diperkaya dengan skenario anomali terarah (duplikat persis, duplikat samar, durasi pendek/panjang, jam mulai pagi/malam, bentrok jadwal tutor/murid/sendiri, batas valid, serta skenario kombinasi prioritas) hingga mencapai rasio proporsional **`60% valid : 20% needs_revision : 20% rejected`**.
2. **Stratified Splitting (`stratify=y`):** Pembagian data `70% Train / 15% Validation / 15% Test` dilakukan secara terstratifikasi agar rasio `60% : 20% : 20%` tetap terjaga identik di setiap subset data.

Bukti distribusi per skenario dan hasil stratifikasi tersedia di [`dataset/MumtazModel.ipynb`](dataset/MumtazModel.ipynb) (Tahap 1.3–1.5 & 2.1).

---

## 5. Pengujian Model pada Data Uji Terpisah (Holdout Test Set)

Pengujian akhir dilakukan pada **Test Set terpisah sebanyak `1.134` baris (`15%`)** yang tidak pernah digunakan pada proses pelatihan maupun validasi. Metrik utama yang digunakan adalah **Macro F1-Score**, **Precision**, dan **Recall** per kelas agar performa pada kelas anomali (`needs_revision` dan `rejected`) terukur setara dengan kelas `valid`.

### 5.1 Hasil Classification Report Model Terpilih (**LightGBM** — Test Set `n = 1.134`)

| No  | Kelas (`validity`)       |  Precision   |    Recall    |   F1-Score   | Jumlah Data Uji (`support`) |
| :-: | :----------------------- | :----------: | :----------: | :----------: | :-------------------------: |
|  1  | `valid`                  |   `1,0000`   |   `1,0000`   |   `1,0000`   |            `680`            |
|  2  | `needs_revision`         |   `1,0000`   |   `1,0000`   |   `1,0000`   |            `227`            |
|  3  | `rejected`               |   `1,0000`   |   `1,0000`   |   `1,0000`   |            `227`            |
|  —  | **Accuracy / Macro Avg** | **`1,0000`** | **`1,0000`** | **`1,0000`** |  **`1.134` (0 kesalahan)**  |

### 5.2 Ringkasan Evaluasi

1. **Recall Kelas Anomali 100%:** Seluruh `227` kasus `needs_revision` dan `227` kasus `rejected` pada data uji terdeteksi tepat tanpa ada yang lolos sebagai `valid`.
2. **Pembanding di Test Set yang Sama:** XGBoost mencapai Macro F1 `1,0000` (0 error), sedangkan Random Forest mencapai Macro F1 `0,9990` (1 kasus `needs_revision` salah terprediksi sebagai `valid`).
3. **Catatan Keterbatasan:** Sebagian sampel anomali (`37%` dari total dataset) berasal dari skenario sintetis berbasis aturan bisnis. Oleh karena itu, model dilengkapi [`app/guardrail.py`](app/guardrail.py) agar tetap akurat pada kasus tepi di produksi.

Bukti lengkap _Classification Report_ dan heatmap _Confusion Matrix 3×3_ tersedia di [`dataset/MumtazModel.ipynb`](dataset/MumtazModel.ipynb) (Tahap 2.3) dan [`artifacts/feature_metadata.json`](artifacts/feature_metadata.json).

---

## 6. Struktur Direktori & Lokasi Bukti

```text
AI-MODEL-MUMTAZ/
├── app/
│   ├── main.py                      # Entrypoint FastAPI (/, /health, /docs, /v1/anomaly/analyze)
│   ├── schemas.py                   # Validasi skema Pydantic untuk Anomaly Detection & Health
│   ├── feature_extractor.py         # Preprocessing & ekstraksi 19 fitur numerik baku
│   ├── guardrail.py                 # Hybrid guardrail deterministik aturan bisnis anomali
│   ├── response_builder.py          # Penyusun validity_reason & findings Bahasa Indonesia
│   └── learning_summary/
│       ├── config.py                # Konfigurasi .env (model Gemini, fallback, timeout)
│       ├── schemas.py               # Kontrak strict Pydantic Zero-PII & LLMOutputSchema
│       ├── prompt_builder.py        # Penyusun prompt terstruktur (scope: session vs monthly)
│       ├── postprocessor.py         # Sanitasi & validasi output LLM
│       ├── llm_client.py            # Client async Google Gemini + retry & auto-fallback
│       └── router.py                # Endpoint POST /v1/learning-summary/summarize
├── artifacts/
│   ├── anomaly_model.pkl            # Artefak model LightGBM terlatih (1,1 MB)
│   └── feature_metadata.json        # Urutan 19 fitur, distribusi dataset, & ringkasan metrik
├── dataset/
│   ├── MumtazModel.ipynb            # Notebook preprocessing, benchmark 3 model, evaluasi, & export
│   └── sessions_with_synthetic.csv  # Dataset latih & evaluasi gabungan (7.557 baris)
├── tests/
│   ├── test_api.py                  # 8 unit test endpoint Anomaly Detection
│   └── test_learning_summary.py     # 11 unit test offline endpoint Generative AI
├── Dockerfile                       # Image Python 3.12-slim + libgomp1 untuk LightGBM
├── docker-compose.yml               # Orchestration container & healthcheck
├── requirements.txt                 # Daftar library Python terpin
└── .env.example                     # Template konfigurasi environment variable Gemini
```
