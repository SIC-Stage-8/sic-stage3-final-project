# ErgoGuard AI — SIC Batch 8 Stage 3

Sistem Pemantauan Postur Kerja dan Pencegahan Dini Cedera Tulang Belakang Berbasis AIoT bagi Pekerja Sektor Informal (Tim **Aku Polinema**).

## Struktur Folder
- `firmware/` — Kode ESP32 DevKit V1 + MPU6050 (Danendra)
- `data/` — Dataset mentah `ergoguard_dataset_raw.csv` & bersih `ergoguard_dataset.csv`
- `ml/` — Training, evaluasi, model `.joblib`, dan `ml_inference.py` (Vincentius)
- `backend/` — Broker client, `bridge.py`, `gemini_coach.py`, `dummy_publisher.py` (Key)
- `dashboard/` — Aplikasi Streamlit (Ahmad Rifqi)

## Setup Cepat (Backend Key)
1. Install dependensi:
   ```powershell
   pip install -r requirements.txt
   ```
2. Salin `.env.example` menjadi `.env`, lalu isi `MQTT_BROKER`, `MQTT_PORT`, `MQTT_USER`, `MQTT_PASS`, dan `GEMINI_API_KEY`.
3. Jalankan `bridge.py` di terminal 1:
   ```powershell
   python backend/bridge.py
   ```
4. Jalankan `dummy_publisher.py` di terminal 2 (simulasi ESP32):
   ```powershell
   python backend/dummy_publisher.py
   ```
