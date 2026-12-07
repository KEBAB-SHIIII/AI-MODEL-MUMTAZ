# Mumtaz Bimbel — AI Service (FastAPI)

Layanan **AI REST API stateless** berbasis **FastAPI** untuk proyek Capstone **Mumtaz Bimbel Dashboard** (aplikasi manajemen operasional bimbingan belajar & portal orang tua). Service ini mengemas **2 modul AI yang sepenuhnya terisolasi** dalam satu container/port (`8000`):

1. **Deteksi Anomali Absensi Tutor (`POST /v1/anomaly/analyze`)** — **Supervised Machine Learning lokal (`LightGBM` + Guardrail Deterministik)** untuk memvalidasi sesi absensi secara _real-time_ demi menjaga akurasi _payroll_ tutor dan _billing_ orang tua.
2. **Ringkasan Belajar Orang Tua (`POST /v1/learning-summary/summarize`)** — **Generative AI (`Google Gemini` Structured Output + Post-Processor Deterministik)** untuk menyusun **Fokus latihan berikutnya** per sesi (`scope: "session"`) dan **Ringkasan perkembangan bulanan** (`scope: "monthly"`) dalam Bahasa Indonesia yang natural dan ramah orang tua.

> **Isolasi Kegagalan & Privasi:**
>
> - Modul Anomaly berjalan **100% lokal** tanpa koneksi eksternal dan tidak pernah menerima teks materi/catatan les. Jika `GEMINI_API_KEY` belum diset, `/health` dan `/v1/anomaly/analyze` tetap berjalan normal, sedangkan `/v1/learning-summary/summarize` mengembalikan `HTTP 503`.
> - Modul Learning Summary menerapkan kebijakan **Zero-PII** (`extra="forbid"`): nama murid, nama tutor, nama sekolah, UUID internal, dan catatan admin ditolak sejak validasi skema (`HTTP 422`).

---

## 1. Arsitektur & Daftar Endpoint

```text
mumtaz-bimbel-dashboard (Node.js / Express + PostgreSQL)
  │
  ├──► POST /v1/anomaly/analyze
  │      └─ Pydantic Schema → 19 Numeric Features → LightGBM (.pkl) → Business Guardrail → JSON Findings
  │
  └──► POST /v1/learning-summary/summarize
         └─ Strict Zero-PII Schema → Scope-Aware Prompt → Gemini Structured Output (+ Retry/Fallback) → Post-Processor Guardrail → Strict JSON
```

| Method & Path                         | Fungsi                                                            | Engine / Model            | Status Kode Utama                 |
| ------------------------------------- | ----------------------------------------------------------------- | ------------------------- | --------------------------------- |
| `GET /`                               | Metadata layanan & daftar endpoint                                | FastAPI                   | `200`                             |
| `GET /health`                         | Cek kesiapan model ML di RAM & status konfigurasi GenAI           | Lokal (tanpa call LLM)    | `200`                             |
| `GET /docs`                           | Dokumentasi interaktif Swagger UI                                 | FastAPI OpenAPI           | `200`                             |
| `POST /v1/anomaly/analyze`            | Klasifikasi anomali absensi (`valid`/`needs_revision`/`rejected`) | LightGBM + Guardrail      | `200`, `422`, `503`               |
| `POST /v1/learning-summary/summarize` | Fokus latihan sesi (`session`) & ringkasan bulanan (`monthly`)    | Google Gemini + Guardrail | `200`, `422`, `502`, `503`, `504` |

---

## 2. Modul 1 — Deteksi Anomali Absensi (`POST /v1/anomaly/analyze`)

### 2.1 Dataset & Strategi Pelatihan

Seluruh proses ekstraksi fitur, pelatihan, dan evaluasi terdokumentasi di [`dataset/feature_extraction.ipynb`](dataset/feature_extraction.ipynb) dengan artefak tersimpan di [`artifacts/anomaly_model.pkl`](artifacts/anomaly_model.pkl) (`1,1 MB`) dan [`artifacts/feature_metadata.json`](artifacts/feature_metadata.json).

- **Sumber Dataset:** [`dataset/sessions_with_synthetic.csv`](dataset/sessions_with_synthetic.csv) — **7.557 baris** (gabungan data absensi riil + skenario anomali sintetis: batas valid, duplikat persis, duplikat samar, durasi terlalu pendek/panjang, jam mulai terlalu pagi/malam, dan bentrok jadwal).
- **Stratified Split (`70% / 15% / 15%`):** `5.289` Train / `1.134` Validation / `1.134` Test.
- **Distribusi Kelas:** `valid` `4.534` (`60,0%`), `needs_revision` `1.511` (`20,0%`), `rejected` `1.512` (`20,0%`).

### 2.2 Perbandingan 3 Kandidat Model & Pemilihan Model

| Model         | Waktu Latih     | Val Accuracy | Val Macro F1 | Test Accuracy | Test Macro F1 | Keputusan                             |
| ------------- | --------------- | ------------ | ------------ | ------------- | ------------- | ------------------------------------- |
| Random Forest | `0,459 dtk`     | `99,91%`     | `99,90%`     | `99,91%`      | `99,90%`      | Baseline                              |
| XGBoost       | `0,793 dtk`     | `99,91%`     | `99,90%`     | `100,00%`     | `100,00%`     | Latih lebih lambat                    |
| **LightGBM**  | **`0,383 dtk`** | **`99,91%`** | **`99,90%`** | **`100,00%`** | **`100,00%`** | **Dipilih (tercepat & 0 error test)** |

Pada Test Set (`1.134` baris), LightGBM mencapai **precision `1,0000`**, **recall `1,0000`**, dan **F1 `1,0000`** untuk ketiga kelas (`0` kesalahan prediksi).

### 2.3 Pipeline 5 Tahap & 19 Fitur Numerik

1. **Validasi Input (`app/schemas.py`):** Menerima `target` (8 field publik), `comparisons` (maks. 500 sesi riwayat `±30` hari milik tutor/murid terkait yang dikirim lebih awal), dan `config` ambang batas dinamis dari backend.
2. **Feature Engineering (`app/feature_extractor.py`):** Mengubah JSON mentah menjadi tepat **19 fitur numerik**:
   - **Durasi & Jam Mulai (6):** `duration_minutes`, `duration_over_limit`, `duration_under_limit`, `start_minute`, `start_over_limit`, `start_under_limit`.
   - **Duplikasi & Kepadatan Harian (5):** `subject_count`, `comparisons_count`, `exact_dup_count`, `fuzzy_dup_count`, `same_tutor_student_date_count`.
   - **Deteksi Bentrok Jadwal / Overlap (5):** `same_student_date_diff_tutor_count`, `time_overlap_count`, `tutor_overlap_diff_student_count`, `student_overlap_diff_tutor_count`, `self_overlap_count`.
   - **Konteks Historis 30 Hari (3):** `tutor_sessions_30d`, `student_sessions_30d`, `duration_diff_from_tutor_mean_30d`.
3. **Inferensi ML (`artifacts/anomaly_model.pkl`):** Model LightGBM dimuat sekali saat FastAPI _lifespan startup_ untuk inferensi milidetik.
4. **Hybrid Guardrail Deterministik (`app/guardrail.py`):** Menutup _boundary discretization gap_ pada pohon keputusan (mis. durasi `181` menit yang tidak muncul pada sampel latih), mendukung perubahan threshold `.env` Backend tanpa perlu _retrain_ `.pkl`, dan menjamin tidak ada _false positive_ tepat di titik batas (`30` / `180` menit, `07:00` / `21:00`).
5. **Response Builder (`app/response_builder.py`):** Menyusun `validity`, `validity_reason`, dan daftar `findings` berbahasa Indonesia dengan `finding_type`: `suspected_duplicate`, `duration_outlier`, `late_start`, `unusual_pattern`.

### 2.4 Aturan Klasifikasi (`rejected` > `needs_revision` > `valid`)

| Status               | Dampak di Aplikasi                          | Kriteria Default                                                                                                                    |
| -------------------- | ------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **`valid`**          | Langsung disetujui (masuk gaji & tagihan)   | Durasi `30–180` menit, mulai `07:00–21:00` WIB, tidak duplikat, tidak bentrok jadwal                                                |
| **`needs_revision`** | Ditahan dari rekap; tutor dapat merevisi    | Durasi `< 30` / `> 180` mnt, mulai `< 07:00` / `> 21:00`, duplikat samar (beda jam), atau bentrok jadwal (tutor/murid/diri sendiri) |
| **`rejected`**       | Ditahan dari rekap; tidak bisa diedit tutor | Duplikat 100% persis (6 atribut identik: `tutor_id`, `student_id`, `subject_ids`, `lesson_date`, `start_time`, `duration_minutes`)  |

<details>
<summary><strong>Contoh Request & Response <code>POST /v1/anomaly/analyze</code></strong></summary>

**Request:**

```json
{
  "target": {
    "id": "99999999-9999-4999-8999-999999999900",
    "tutor_id": "6daa16aa-6e13-430f-8fab-fd153fa48628",
    "student_id": "862cdfac-370d-493e-a3d7-0104f4c56ebf",
    "subject_ids": ["8cee3629-d670-4cc6-91ca-b0949f8a93d7"],
    "lesson_date": "2026-10-10",
    "start_time": "08:15",
    "duration_minutes": 181,
    "submitted_at": "2026-10-10T10:30:00.000Z"
  },
  "comparisons": [],
  "config": {
    "durationOutlierMinutes": 180,
    "durationMinMinutes": 30,
    "lateStartAfter": "21:00",
    "earlyStartBefore": "07:00"
  }
}
```

**Response (`HTTP 200`):**

```json
{
  "validity": "needs_revision",
  "validity_reason": "Perlu konfirmasi/revisi: Durasi sesi tercatat 181 menit, melebihi batas maksimal 180 menit (+1 menit).",
  "findings": [
    {
      "lesson_session_id": "99999999-9999-4999-8999-999999999900",
      "related_lesson_session_id": null,
      "is_anomaly": true,
      "finding_type": "duration_outlier",
      "severity": "low",
      "reason": "Durasi sesi tercatat 181 menit, melebihi batas maksimal 180 menit (+1 menit).",
      "evidence_summary": "Rentang les pukul 08:15–11:16 WIB (181 menit) melampaui ambang wajar 180 menit.",
      "suggested_action": "review"
    }
  ]
}
```

</details>

---

## 3. Modul 2 — Ringkasan Belajar Orang Tua (`POST /v1/learning-summary/summarize`)

### 3.1 Arsitektur Model & Resiliensi (`app/learning_summary/`)

- **Provider & Structured Output:** Google Gemini API via `google-genai` (async `client.aio`) dengan `response_mime_type="application/json"` dan `response_schema=LLMOutputSchema` agar respons selalu terstruktur.
- **Model Utama:** `gemini-3.5-flash-lite` dengan `thinking_level=MINIMAL` (latensi target ~1,5–5 detik) dan `temperature=0.25` (rendah untuk menekan halusinasi).
- **Retry & Fallback Otomatis (`llm_client.py`):** Retry singkat untuk error `5xx` transien (`503 UNAVAILABLE`), lalu otomatis beralih ke `LEARNING_SUMMARY_FALLBACK_MODELS` (`gemini-3.6-flash` → `gemini-3.5-flash`) dalam satu budget timeout total `24 detik` (lebih kecil dari timeout `30 detik` Backend Dashboard).
- **Stateless:** Tidak menyimpan cache atau koneksi database; caching persisten + invalidasi SHA-256 `source_fingerprint` dikelola di PostgreSQL Backend Dashboard.

### 3.2 Pemisahan Peran Prompt Berdasarkan `scope` (`prompt_builder.py`)

Satu endpoint menangani 2 cakupan dengan system prompt terpisah (`build_prompts`) tanpa mengubah kontrak JSON:

| Cakupan (`scope`) | Jumlah Sesi  | Peran Field `summary`                                                                                                                                                                                   |
| ----------------- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`session`**     | Tepat `1`    | **Fokus latihan berikutnya** (2–3 kalimat, ~180–400 karakter): arahan prioritas latihan & kelanjutan materi sesuai jenjang — **tidak** mengulang blok `Catatan tutor` asli yang sudah tampil di UI.     |
| **`monthly`**     | `1–100` sesi | **Ringkasan perkembangan bulanan** (2–4 kalimat): topik utama, arah tren (`meningkat`/`stabil`/`menurun`, atau jujur menyatakan data belum cukup jika `< 3` sesi), fokus dominan, dan kendala berulang. |

### 3.3 Keamanan, Privasi & Guardrail Output (`schemas.py`, `prompt_builder.py`, `postprocessor.py`)

- **Zero-PII & Strict Contract (`extra="forbid"`):** Menolak field PII (`student_name`, `tutor_name`, `school_name`, UUID, `admin_note`) dengan `HTTP 422`. Prompt juga melarang penyalinan nama murid bila terselip di dalam catatan bebas tutor.
- **Gaya Bahasa Natural Lintas Jenjang (PAUD–SMA):** Menggunakan Bahasa Indonesia ringkas, langsung ke inti, bebas frasa kaku khas AI, tanpa panggilan `"Ananda"` / `"anak"` / `"putra/putri"`, serta mampu menormalisasi singkatan & typo catatan tutor (`mtr`, `blm`, `kdl`, `fks`, dll.).
- **Prompt Injection Defense & Legacy Data:** Data sesi dibungkus blok `<sessions_data>` sebagai data murni. Mendukung multi-mapel (`1–5` mapel per sesi) dan `learning_notes: null` (string kosong otomatis dinormalisasi menjadi `null`).
- **Post-Processor Deterministik (`postprocessor.py`):**
  - Whitelist tepat 6 field sesuai `@mumtaz/contracts` (`overall_status`, `summary`, `strengths`, `areas_to_improve`, `subjects_covered`, `model`) — key ekstra seperti `parent_tips` dibuang otomatis.
  - Truncate aman (`summary <= 1000`, bullet `<= 240`, `subject_name <= 80`), batas item (`strengths` / `areas_to_improve <= 5`, `subjects_covered <= 15`), dedup _case-insensitive_.
  - Kanonisasi ejaan `subject_name` mengikuti daftar input dan membuang mata pelajaran halusinasi.
- **Mapping HTTP Error Aman:** `422` (payload tidak valid), `502` (error upstream/output tidak valid), `503` (API key belum dikonfigurasi), `504` (timeout LLM) — tanpa pernah membocorkan API key atau stack trace.

<details>
<summary><strong>Contoh Request & Response <code>POST /v1/learning-summary/summarize</code> (<code>scope: "session"</code>)</strong></summary>

**Request:**

```json
{
  "scope": "session",
  "period": "2026-11",
  "student_grade": "TK",
  "sessions": [
    {
      "lesson_date": "2026-11-28",
      "subjects": ["Bahasa Indonesia", "Bahasa Inggris"],
      "duration_minutes": 60,
      "learning_material": "Materi Vocabulary dan Materi SPOK",
      "learning_notes": "Bahasa Inggris sudah sangat baik memahami kosakata sesuai usianya, sedangkan Bahasa Indonesia masih lemah dan belum bisa membedakan susunan kalimat yang benar. Perlu diseimbangkan keduanya."
    }
  ]
}
```

**Response (`HTTP 200`):**

```json
{
  "overall_status": "good",
  "summary": "Pertemuan berikutnya dapat memprioritaskan latihan pengenalan struktur kalimat SPOK dalam Bahasa Indonesia secara bertahap agar kemampuan menyusun kata makin terbiasa. Kosakata Bahasa Inggris yang sudah dikuasai dengan baik dapat terus dijaga melalui variasi latihan interaktif yang seimbang.",
  "strengths": [
    "Pemahaman kosakata Bahasa Inggris sangat baik dan sesuai jenjang usianya"
  ],
  "areas_to_improve": [
    "Pengenalan dan pembedaan struktur kalimat Bahasa Indonesia yang benar"
  ],
  "subjects_covered": [
    {
      "subject_name": "Bahasa Indonesia",
      "highlight": "Materi SPOK masih memerlukan latihan bertahap untuk membiasakan struktur kalimat yang tepat."
    },
    {
      "subject_name": "Bahasa Inggris",
      "highlight": "Penguasaan kosakata (vocabulary) sangat baik sesuai jenjang usianya."
    }
  ],
  "model": "gemini-3.5-flash-lite"
}
```

</details>

---

## 4. Tech Stack & Struktur Repository

- **Runtime & API:** Python `3.12`, FastAPI `0.162.2`, Uvicorn `0.54.0`, Pydantic `2.14.3`
- **Machine Learning:** LightGBM `4.7.0`, Scikit-learn `1.6.1`, Pandas `3.1.1`, NumPy `2.5.5`, Joblib `1.6.0`
- **Generative AI:** `google-genai` `3.6.1`, `python-dotenv` `1.2.4`
- **Testing & Container:** Pytest `9.2.0`, HTTPX `0.28.1`, Docker & Docker Compose

```text
AI-MODEL-MUMTAZ/
├── app/
│   ├── main.py                      # Entrypoint FastAPI (/, /health, /v1/anomaly/analyze + router)
│   ├── schemas.py                   # Skema Pydantic Anomaly & HealthResponse
│   ├── feature_extractor.py         # Transformasi JSON sesi -> 19 fitur numerik
│   ├── guardrail.py                 # Guardrail deterministik batas aturan bisnis anomaly
│   ├── response_builder.py          # Generator validity_reason & findings Bahasa Indonesia
│   └── learning_summary/
│       ├── config.py                # Loader .env (model, fallback, timeout, thinking_level)
│       ├── schemas.py               # Kontrak strict Pydantic Request/Response + LLMOutputSchema
│       ├── prompt_builder.py        # Prompt builder terpisah (session: Fokus latihan vs monthly)
│       ├── postprocessor.py         # Guardrail sanitasi output LLM & kanonisasi mapel
│       ├── llm_client.py            # Client async Gemini + retry 5xx + fallback model otomatis
│       └── router.py                # APIRouter: POST /v1/learning-summary/summarize
├── artifacts/
│   ├── anomaly_model.pkl            # Model LightGBM terlatih (1,1 MB)
│   └── feature_metadata.json        # Daftar 19 fitur, distribusi dataset, & metrik evaluasi
├── dataset/
│   ├── feature_extraction.ipynb     # Notebook ekstraksi 19 fitur, benchmark 3 model, & ekspor .pkl
│   └── sessions_with_synthetic.csv  # Dataset latih & evaluasi (7.557 baris)
├── tests/
│   ├── test_api.py                  # 8 test Anomaly Detection (/health, batas, duplikat, overlap, config)
│   └── test_learning_summary.py     # 11 test offline GenAI (kontrak, zero-PII, prompt scope, guardrail, fallback)
├── .env.example                     # Template environment variable GenAI
├── Dockerfile                       # Image Python 3.12-slim + libgomp1 (LightGBM)
├── docker-compose.yml               # Orchestration container + healthcheck bawaan
├── requirements.txt                 # Pinned Python dependencies
└── pytest.ini
```

---

## 5. Konfigurasi Environment (`.env`)

Salin `.env.example` menjadi `.env` (file `.env` diabaikan oleh `.gitignore`). Untuk menjalankan modul Anomaly saja atau seluruh unit test offline, file `.env` bersifat **opsional**.

```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here
LEARNING_SUMMARY_MODEL=gemini-3.5-flash-lite
LEARNING_SUMMARY_FALLBACK_MODELS=gemini-3.6-flash,gemini-3.5-flash
LEARNING_SUMMARY_THINKING_LEVEL=MINIMAL
LEARNING_SUMMARY_LLM_TIMEOUT_SECONDS=24
LEARNING_SUMMARY_TEMPERATURE=0.25
LEARNING_SUMMARY_MAX_OUTPUT_TOKENS=1536
```

---

## 6. Cara Menjalankan & Verifikasi

### Opsi A — Docker Compose (Direkomendasikan)

```powershell
# Build image & jalankan di port 8000 (otomatis memuat .env jika ada)
docker compose up --build -d

# Verifikasi healthcheck
curl http://localhost:8000/health

# Jalankan seluruh 19 unit test di dalam container
docker compose run --rm ai-anomaly pytest -v

# Hentikan container
docker compose down
```

### Opsi B — Lokal Menggunakan Python `venv`

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Jalankan server (Swagger UI tersedia di http://localhost:8000/docs)
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Jalankan seluruh 19 unit test (100% offline, tanpa kuota Gemini)
pytest -v
```

### Cakupan Pengujian Otomatis (`19/19 passed`)

| Suite Test                       | Jumlah | Cakupan Verifikasi                                                                                                                                                                                                                                               |
| -------------------------------- | ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tests/test_api.py`              | `8`    | `/health`, batas durasi (`29`/`30`/`180`/`181` mnt), batas jam (`06:59`/`07:00`/`21:00`/`21:01`), duplikat persis & samar, overlap jadwal, prioritas `rejected > needs_revision`, config dinamis                                                                 |
| `tests/test_learning_summary.py` | `11`   | Happy path `session` & `monthly`, dedup & kanonisasi mapel, `learning_notes: null`, penolakan multi-sesi pada `session`, Zero-PII `422`, sanitasi output & hapus key liar, error `502`/`503`/`504`, auto-fallback `503`, pemisahan prompt `session` vs `monthly` |

---

## 7. Integrasi dengan `mumtaz-bimbel-dashboard`

Tambahkan konfigurasi berikut di `backend/.env` pada repositori Fullstack (ganti `localhost` ke `host.docker.internal` bila Backend berjalan di dalam Docker):

```env
# 1. Anomaly Detection (LightGBM)
ANOMALY_SERVICE_URL=http://localhost:8000
ANOMALY_MODEL_NAME=anomaly-lgbm-v1
ANOMALY_DURATION_OUTLIER_MINUTES=180
ANOMALY_DURATION_MIN_MINUTES=30
ANOMALY_LATE_START_AFTER=21:00
ANOMALY_EARLY_START_BEFORE=07:00
ANOMALY_PROVIDER_TIMEOUT_MS=20000

# 2. Generative AI Learning Summary (Google Gemini)
LEARNING_SUMMARY_SERVICE_URL=http://localhost:8000
LEARNING_SUMMARY_MODEL_NAME=
LEARNING_SUMMARY_TIMEOUT_MS=30000
```

Pastikan saat Backend Dashboard dijalankan (`npm run dev -w backend`), log startup `api_listening` menampilkan `"anomaly_provider": "ml_fastapi"` dan `"learning_summary_provider": "genai_fastapi"`.
