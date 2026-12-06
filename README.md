# ErgoGuard AI

Proyek tim **Aku Polinema** untuk **Samsung Innovation Campus (SIC) Batch 8 - Selection Phase 3 (AI: Crafting Thoughts for Machines)**.

ErgoGuard AI adalah prototipe *wearable* pemantau postur duduk berbasis ESP32 DevKit V1 dan sensor MPU6050 untuk membantu mencegah cedera punggung pada pekerja sektor informal (penjahit, pengrajin, atau pekerja administrasi).

---

## Cara Kerja Sistem

Alur data berjalan secara *real-time* dari sensor ke aktuator dan dashboard:

```text
[MPU6050 (50 Hz)]
       |
       v
[ESP32 DevKit V1: hitung pitch, roll, accel_mag, gyro_var per window 2 detik]
       |
       +---> MQTT Publish: ergoguard/{device_id}/sensor
       |            |
       |            v
       |     [backend/bridge.py + ml/ml_inference.py] ---> [Thread: backend/gemini_coach.py]
       |            |                                                |
       |            +---> Publish .../prediction                     +---> Publish .../advice
       |            |                                                          |
       <------------+                                                          v
       |                                                            [dashboard/ Streamlit]
       v
[LED RGB (GPIO 25/26/27) + Buzzer / Vibration Motor (GPIO 18)]
```

Penjelasan singkat tiap tahap:
1. **ESP32** membaca MPU6050 lalu menghitung 4 fitur (`pitch`, `roll`, `accel_mag`, `gyro_var`) per window 2 detik (overlap 50%).
2. Data dikirim lewat **MQTT TLS (EMQX Cloud Serverless, port 8883)** ke `backend/bridge.py`.
3. **Model Machine Learning (`Scikit-learn`)** memprediksi kondisi postur dan langsung mengirim hasilnya ke topik `.../prediction` agar LED RGB dan buzzer di ESP32 menyala sesuai kelas.
4. **Gemini API (`backend/gemini_coach.py`)** berjalan terpisah di background untuk membuat penjelasan singkat dan saran peregangan ke dashboard Streamlit. Jika API error atau internet putus, deteksi postur dan peringatan LED/buzzer tetap berjalan normal.

---

## Kelas Postur dan Aksi Aktuator

| Label (`label`) | Kondisi Postur | LED RGB | Buzzer / Vibration |
|---|---|---|---|
| `Ideal` | Tegak (0-15 derajat), gerak wajar | Hijau menyala | Mati |
| `Membungkuk_Ringan` | Condong ke depan (16-30 derajat) | Kuning menyala | Mati |
| `Membungkuk_Ekstrem` | Membungkuk tajam (>30 derajat) atau miring ekstrem | Merah menyala | Bunyi/getar intermiten |
| `Sedentary` | Duduk diam tanpa variasi gerak (`gyro_var` mendekati 0) | Biru berkedip | Mati |

---

## Topik MQTT (`ergoguard/{device_id}/...`)

| Topik | Pengirim -> Penerima | Isi Payload |
|---|---|---|
| `.../sensor` | ESP32 -> Python Bridge & Streamlit | `device_id`, `seq`, `ts` (epoch NTP), `pitch`, `roll`, `accel_mag`, `gyro_var` |
| `.../prediction` | Python Bridge -> ESP32 & Streamlit | `device_id`, `seq` (sama dengan sensor), `ts`, `label`, `confidence`, `model_version` |
| `.../advice` | Python Gemini -> Streamlit | `device_id`, `seq`, `ts`, `label`, `source` (`"gemini"` / `"lokal"`), `status` (`"ok"` / `"error"`), `explanation`, `recommendations` |
| `.../status` | ESP32 (Last Will) -> Streamlit | `"online"` atau `"offline"` (`retain=true`) |

---

## Struktur Folder

```text
ergoguard-ai/
├── firmware/                    # Danendra: kode ESP32 (.ino / PlatformIO)
├── data/                        # Danendra & Vincentius: dataset raw dan cleaned (.csv)
├── ml/                          # Vincentius: script training, evaluasi, dan model .joblib
│   └── ml_inference.py          # Wrapper predict(pitch, roll, accel_mag, gyro_var)
├── backend/                     # Key: MQTT bridge, Gemini coach, dummy publisher, dan QA
│   ├── bridge.py                # Subscribe sensor -> predict ML -> publish prediction -> log CSV -> thread Gemini
│   ├── gemini_coach.py          # Pemanggil Gemini API (cooldown 20s, skip Ideal, fallback 3 model)
│   ├── chat_coach_helper.py     # Helper tanya-jawab chat Streamlit (TC-05)
│   ├── mqtt_config.py           # Pembaca .env dan koneksi paho-mqtt (TLS 8883 / 1883)
│   ├── dummy_publisher.py       # Simulasi ESP32 untuk tes tanpa hardware
│   ├── live_smoke_test.py       # Tes koneksi live ke broker EMQX + bridge + Gemini
│   └── test_qa_backend.py       # Unit test QA (TC-09, TC-10, TC-11)
├── dashboard/                   # Ahmad Rifqi: aplikasi Streamlit (app.py)
├── .env.example                 # Contoh variabel environment (tanpa password/API key)
├── .gitignore                   # Mengabaikan .env dan ergoguard_demo_log.csv
└── requirements.txt             # Daftar library Python
```

---

## Tugas Masing-Masing Anggota Tim

### 1. Danendra (Hardware, Firmware ESP32, & Dataset Mentah)
- **Pin GPIO ESP32 DevKit V1:**
  - `MPU6050` (I2C `0x68`): `VCC/GND -> 3V3/GND`, `SDA -> GPIO 21`, `SCL -> GPIO 22`
  - `OLED SSD1306` (opsional, I2C `0x3C`): paralel di `GPIO 21` / `GPIO 22`
  - `LED RGB`: `R -> GPIO 25`, `G -> GPIO 26`, `B -> GPIO 27` (pasang resistor 220 ohm di tiap pin)
  - `Buzzer / Vibration Motor`: `Signal -> GPIO 18`
  - `Push Button` kalibrasi titik nol: `GPIO 4` (`INPUT_PULLUP`)
- **Langkah kerja:**
  1. Rekam data sensor asli minimal 240 baris (minimal 60 baris per kelas) ke `data/ergoguard_dataset_raw.csv` dengan kolom `timestamp` (ISO-8601) dan `session_id`.
  2. Hubungkan ESP32 ke EMQX Cloud TLS port `8883` memakai kredensial di grup WA + file CA Certificate.
  3. Kirim data 4 fitur ke `.../sensor`, aktifkan Last Will `.../status`, dan atur LED/buzzer berdasarkan `label` dari topik `.../prediction` (jangan pakai `if-else` manual dari sudut di ESP32).

### 2. Vincentius (Data Cleansing & Machine Learning)
- **Langkah kerja:**
  1. Bersihkan `data/ergoguard_dataset_raw.csv` (buang outlier atau baris transisi antar-postur).
  2. Gunakan `timestamp` dan `session_id` untuk membagi data 80% latih / 20% uji agar window yang overlap tidak bocor ke data uji, lalu hapus kedua kolom itu dan simpan ke `data/ergoguard_dataset.csv` (5 kolom: `pitch,roll,accel_mag,gyro_var,label`).
  3. Latih dan bandingkan **Random Forest** vs **SVM** di `scikit-learn` (target akurasi >= 90%), lalu simpan metrik (Accuracy, Precision, Recall, F1-Score) dan gambar Confusion Matrix.
  4. Simpan model terbaik ke **`ml/ergoguard_model.joblib`**. File `ml/ml_inference.py` sudah otomatis membaca file tersebut begitu tersedia.

### 3. Ahmad Rifqi (Dashboard Streamlit)
- **Langkah kerja:**
  1. Buat `dashboard/app.py` dan pakai fungsi dari `backend/mqtt_config.py` untuk subscribe ke topik `sensor`, `prediction`, `advice`, dan `status`.
  2. Pakai `@st.cache_resource` dan `queue.Queue()` supaya koneksi MQTT tidak putus-nyambung setiap Streamlit melakukan *rerun*.
  3. Tampilkan status perangkat (`online`/`offline`), angka `pitch`/`roll`, kartu kelas postur + `confidence`, grafik historis, kotak `advice` (tampilkan `"Penjelasan tidak tersedia"` kalau `status == "error"`), dan chat yang memanggil `ask_ergoguard_coach()` dari `backend/chat_coach_helper.py`.
  4. Selama alat fisik belum dinyalakan, pakai `python backend/dummy_publisher.py` untuk mengetes tampilan.

### 4. Key (MQTT Broker, Backend Bridge, Gemini, & QA)
- **Yang sudah tersedia di `backend/`:**
  - `bridge.py` membaca sensor, menjalankan prediksi ML tanpa menunggu Gemini, lalu menyimpan log pengujian nyata ke `backend/ergoguard_demo_log.csv`.
  - `gemini_coach.py` melewati panggilan API saat kelas `Ideal` (memakai teks lokal), memberi jeda cooldown 20 detik, memakai `thinkingLevel: MINIMAL`, dan otomatis pindah model (`gemini-3.5-flash-lite` -> `gemini-3.1-flash-lite` -> `gemini-3.6-flash`) dengan batas timeout total 10 detik.

---

## Cara Menjalankan Proyek

### 1. Persiapan Awal
```powershell
git clone https://github.com/SIC-Stage-8/sic-stage3-final-project.git
cd sic-stage3-final-project
pip install -r requirements.txt
copy .env.example .env
```
Isi `.env` dengan host EMQX Cloud, port (`8883`), username/password, dan `GEMINI_API_KEY`. File `.env` sudah masuk `.gitignore` jadi tidak akan ikut ter-upload ke GitHub.

### 2. Jalankan Tes QA Otomatis (Tanpa Broker/Internet)
```powershell
python backend/test_qa_backend.py
```

### 3. Jalankan Smoke Test Live (Koneksi EMQX + Bridge + Gemini)
```powershell
python backend/live_smoke_test.py
```

### 4. Jalankan Program Utama
- Terminal 1 (Backend ML & Gemini):
  ```powershell
  python backend/bridge.py
  ```
- Terminal 2 (Simulasi ESP32 - lewati jika ESP32 fisik sudah aktif):
  ```powershell
  python backend/dummy_publisher.py
  ```
- Terminal 3 (Dashboard - setelah `dashboard/app.py` dibuat):
  ```powershell
  streamlit run dashboard/app.py
  ```
