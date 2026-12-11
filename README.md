# ErgoGuard AI

Proyek tim **Aku Polinema** (Politeknik Negeri Malang) untuk **Samsung Innovation Campus (SIC) Batch 8 - Selection Phase 3 (AI: Crafting Thoughts for Machines)**.

ErgoGuard AI adalah prototipe wearable pemantau postur duduk berbasis ESP32 DevKit V1 dan sensor MPU6050/MPU6500 untuk membantu mencegah cedera punggung pada pekerja sektor informal (penjahit, pengrajin, dan pekerja administrasi).

- **Live Dashboard Streamlit:** https://ergoguard-ai.streamlit.app/
- **Tim Aku Polinema:** Danendra Adhipramana, Vincentius Leonanda Prabowo, Ahmad Rifqi Hendriansyah, Key Firdausi Alfarel

---

## Cara Kerja Sistem

Alur data berjalan secara real-time dari sensor fisik ke model ML, aktuator lokal, dan dashboard:

```text
[MPU6050/MPU6500 (50 Hz)]
       |
       v
[ESP32 DevKit V1: hitung pitch, roll, accel_mag, gyro_var per window 2 detik]
       |---> [On-device Decision Tree + Sedentary Tracker] ---> [LED RGB (25/26/27) + Buzzer (14) + OLED]
       |
       +---> MQTT Publish: ergoguard/ergoguard-01/sensor
                    |
                    +---> [dashboard/app.py (Streamlit + Random Forest .joblib + Gemini Coach)]
                    |
                    +---> [backend/bridge.py + ml/ml_inference.py] ---> [backend/gemini_coach.py]
                                 |                                               |
                                 +---> Publish .../prediction                    +---> Publish .../advice
```

Ringkasan tiap tahap:
1. **ESP32** membaca sensor IMU 50 Hz, menghitung 4 fitur (`pitch`, `roll`, `accel_mag`, `gyro_var`) per window 2 detik (overlap 50%), menjalankan inferensi Decision Tree on-device untuk respons aktuator lokal, lalu mengirim data lewat MQTT setiap 1 detik.
2. **Model Machine Learning (`scikit-learn`)** dilatih dari dataset sensor nyata (400 baris raw dari 5 subjek / 20 sesi -> 288 baris bersih) dengan `StratifiedGroupKFold` dan `LeaveOneGroupOut` untuk mencegah kebocoran data antar-sesi.
   - **Random Forest (final `.joblib`):** Accuracy **96.88%**, F1-Macro **96.96%**, Leave-One-Person-Out **92.71%**, 0 kesalahan kritis `Ideal <-> Membungkuk_Ekstrem`.
   - **SVM (pembanding):** Accuracy **95.31%**, F1-Macro **94.99%**.
   - **Decision Tree (on-device ESP32):** Accuracy per-sesi **91.0%**, Leave-One-Person-Out **95.1%**.
3. **Deteksi Sedentary** memakai tracker durasi diam (`ml/sedentary.py` dan `updateSedentary()` di ESP32): kelas `Sedentary` aktif bila postur `Ideal` bertahan dengan median `gyro_var < 0.5` selama `>= 60` detik.
4. **AI Ergonomics Coach (Google Gemini API)** berjalan terpisah dari jalur utama ML. Jika layanan Gemini error atau internet terputus, klasifikasi postur dan peringatan LED/buzzer tetap berjalan normal.

---

## Kelas Postur dan Aksi Aktuator

| Label (`label`) | Kondisi Postur | LED RGB (GPIO 25/26/27) | Active Buzzer (GPIO 14) |
|---|---|---|---|
| `Ideal` | Duduk tegak dalam batas ergonomis, gerak kerja wajar | Hijau menyala | Mati |
| `Membungkuk_Ringan` | Badan mulai condong ke depan | Kuning menyala | Mati |
| `Membungkuk_Ekstrem` | Membungkuk tajam atau miring ekstrem | Merah menyala | 2x beep (120 ms ON / 80 ms OFF) saat label berubah |
| `Sedentary` | Postur tegak namun diam (`median gyro_var < 0.5` selama `>= 60` detik) | Ungu menyala | 3x beep (250 ms ON / 150 ms OFF) saat label berubah |

---

## Topik MQTT (`ergoguard/{device_id}/...`)

| Topik | Pengirim -> Penerima | Isi Payload |
|---|---|---|
| `.../sensor` | ESP32 -> Bridge & Streamlit | `team`, `device_id`, `seq`, `pitch`, `roll`, `accel_mag`, `gyro_var`, `edge_label`, `edge_confidence`, `edge_still_s` |
| `.../prediction` | Python Bridge -> ESP32 & Streamlit | `device_id`, `seq`, `ts`, `label`, `confidence`, `model_version` |
| `.../advice` | Python Gemini -> Streamlit | `device_id`, `seq`, `ts`, `label`, `source` (`"gemini"` / `"lokal"`), `status` (`"ok"` / `"error"`), `explanation`, `recommendations` |
| `.../status` | ESP32 (Last Will) -> Streamlit | `"online"` atau `"offline"` (`retain=true`) |

---

## Struktur Folder

```text
ergoguard-ai/
├── firmware/
│   └── ergoguard_esp32.ino        # Firmware ESP32 (MPU6050/6500, OLED, LED RGB, Buzzer GPIO 14, Decision Tree, MQTT)
├── data/
│   ├── ergoguard_dataset_raw.csv  # Dataset mentah sensor nyata (400 baris, 5 subjek, 20 sesi)
│   ├── ergoguard_dataset.csv      # Dataset bersih siap latih (288 baris, 5 kolom)
│   └── ErgoGuard_Dataset.xlsx     # Rekap dataset Excel
├── ml/
│   ├── clean_and_train.py         # Cleansing, StratifiedGroupKFold, LOPO, training RF vs SVM
│   ├── sedentary.py               # Tracker durasi diam (>= 60 detik) untuk kelas Sedentary
│   ├── excluded.py                # Daftar sesi pelanggaran protokol yang dibuang saat cleansing
│   ├── ml_inference.py            # Wrapper predict(pitch, roll, accel_mag, gyro_var) -> 4 kelas
│   ├── rekam_data.py              # Utility perekaman dataset dari ESP32 via MQTT
│   ├── ergoguard_model.joblib     # Model Random Forest final (Accuracy 96.88%)
│   ├── training_report.txt        # Laporan lengkap metrik evaluasi dan confusion matrix
│   ├── confusion_matrix.png       # Visualisasi confusion matrix data uji
│   └── ErgoGuard_AI_Colab.ipynb   # Notebook pelatihan dan evaluasi di Google Colab
├── backend/
│   ├── bridge.py                  # Subscribe sensor -> predict ML -> publish prediction -> log CSV -> thread Gemini
│   ├── gemini_coach.py            # Pemanggil Gemini API (cooldown 20s, skip Ideal, fallback 3 model, timeout 10s)
│   ├── chat_coach_helper.py       # Helper tanya-jawab chat Streamlit (TC-05)
│   ├── mqtt_config.py             # Pembaca .env dan koneksi paho-mqtt (TLS 8883 / Non-TLS 1883)
│   ├── dummy_publisher.py         # Simulasi ESP32 untuk tes tanpa perangkat fisik
│   ├── live_smoke_test.py         # Tes koneksi live broker MQTT + bridge + Gemini
│   └── test_qa_backend.py         # Unit test QA otomatis (TC-09, TC-10, TC-11)
├── dashboard/
│   ├── app.py                     # Aplikasi web Streamlit (Live MQTT, CSV Replay, grafik, AI Coach)
│   └── Dashboard_ErgoGuard.ipynb  # Notebook pengembangan dashboard
├── docs/
│   └── diagrams/                  # Diagram wiring, alur sistem, arsitektur IoT-AI, LLM, foto alat, screenshot dashboard
├── .env.example                   # Contoh variabel environment (tanpa kredensial asli)
├── .gitignore                     # Mengabaikan .env, log lokal, dan __pycache__
└── requirements.txt               # Daftar library Python
```

---

## Cara Menjalankan Proyek

### 1. Instalasi Dependensi
```powershell
git clone https://github.com/SIC-Stage-8/sic-stage3-final-project.git
cd sic-stage3-final-project
pip install -r requirements.txt
copy .env.example .env
```
Isi `.env` sesuai konfigurasi broker MQTT dan `GEMINI_API_KEY` masing-masing (file `.env` diabaikan oleh `.gitignore`). Untuk firmware ESP32, isi `WIFI_SSID` dan `WIFI_PASS` pada `firmware/ergoguard_esp32.ino` sebelum upload via Arduino IDE.

### 2. Latih Ulang Model ML (Opsional)
```powershell
python ml/clean_and_train.py
```

### 3. Jalankan Tes QA Otomatis
```powershell
python backend/test_qa_backend.py
```

### 4. Jalankan Dashboard & Backend
- Dashboard Streamlit (mendukung mode Live MQTT dan simulasi CSV Replay tanpa hardware):
  ```powershell
  streamlit run dashboard/app.py
  ```
- Backend MQTT Bridge + Gemini Coach (opsional untuk arsitektur bridge terpisah):
  ```powershell
  python backend/bridge.py
  ```
- Simulasi ESP32 (jika perangkat fisik belum aktif):
  ```powershell
  python backend/dummy_publisher.py
  ```
