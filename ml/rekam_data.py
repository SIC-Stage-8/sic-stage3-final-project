"""
ErgoGuard AI - Perekam dataset dari MQTT (ESP32 -> broker -> CSV)

ESP32 mengirim fitur tiap 1 detik ke topik ergoguard/ergoguard-01/sensor.
Skrip ini mendengarkan topik itu lalu menyimpan tiap pesan sebagai 1 baris CSV
dengan timestamp, session_id, dan label.

Contoh:
  # 1) Uji noise sensor (sensor diletakkan diam di meja, tidak disimpan)
  python ml/rekam_data.py --cek --jumlah 30

  # 2) Rekam 1 sesi
  python ml/rekam_data.py --nama vincent --label Ideal --sesi 5
  python ml/rekam_data.py --nama vincent --label Sedentary --sesi 5

Hasil ditambahkan ke data/rekam_ulang.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import paho.mqtt.client as mqtt

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["Ideal", "Membungkuk_Ringan", "Membungkuk_Ekstrem", "Sedentary"]
COLS = ["timestamp", "session_id", "device_id", "seq", "pitch", "roll", "accel_mag", "gyro_var", "label"]
SLUG = {"Ideal": "ideal", "Membungkuk_Ringan": "mr", "Membungkuk_Ekstrem": "me", "Sedentary": "sedentary"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nama", help="nama subjek, contoh: vincent")
    ap.add_argument("--label", choices=LABELS)
    ap.add_argument("--sesi", type=int, default=5, help="nomor sesi (pakai 5 dst. agar tidak bentrok dengan data lama)")
    ap.add_argument("--jumlah", type=int, default=65, help="jumlah baris yang direkam (1 baris = 1 detik)")
    ap.add_argument("--cek", action="store_true", help="hanya tampilkan statistik, tidak menyimpan")
    ap.add_argument("--broker", default="broker.hivemq.com")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--topic", default="ergoguard/ergoguard-01/sensor")
    ap.add_argument("--out", default=str(ROOT / "data" / "rekam_ulang.csv"))
    args = ap.parse_args()

    if not args.cek and (not args.nama or not args.label):
        ap.error("--nama dan --label wajib diisi (kecuali mode --cek)")

    session_id = "cek_meja" if args.cek else f"{args.nama.lower().replace(' ', '-')}_{SLUG[args.label]}_s{args.sesi}"
    rows: list[dict] = []

    def on_connect(client, userdata, flags, reason_code, properties=None):
        print(f"[MQTT] terhubung ke {args.broker} -> subscribe {args.topic}")
        client.subscribe(args.topic, qos=1)

    def on_message(client, userdata, msg):
        try:
            d = json.loads(msg.payload.decode())
            row = {
                "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                "session_id": session_id,
                "device_id": d.get("device_id", ""),
                "seq": d.get("seq", ""),
                "pitch": float(d["pitch"]),
                "roll": float(d["roll"]),
                "accel_mag": float(d["accel_mag"]),
                "gyro_var": float(d["gyro_var"]),
                "label": args.label or "",
            }
        except (ValueError, KeyError, TypeError):
            return
        if len(rows) >= args.jumlah:
            return
        rows.append(row)
        print(f"  [{len(rows):>3}/{args.jumlah}] pitch={row['pitch']:7.2f} roll={row['roll']:7.2f} "
              f"accel={row['accel_mag']:.3f} gyro_var={row['gyro_var']:.4f}")

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"ergoguard-rekam-{int(time.time())}")
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(args.broker, args.port, keepalive=30)
    client.loop_start()

    print(f"[REKAM] sesi={session_id} label={args.label or '-'} target={args.jumlah} baris. Ctrl+C untuk batal.")
    last, idle = 0, 0
    try:
        while len(rows) < args.jumlah:
            time.sleep(1)
            idle = idle + 1 if len(rows) == last else 0
            last = len(rows)
            if idle == 10:
                print("[WARN] 10 detik tidak ada data. Cek ESP32 menyala & tersambung WiFi/MQTT.")
    except KeyboardInterrupt:
        print("\n[BATAL] perekaman dihentikan.")
    finally:
        client.loop_stop()
        client.disconnect()

    if not rows:
        sys.exit("[ERROR] Tidak ada data yang diterima.")

    gv = [r["gyro_var"] for r in rows]
    pt = [r["pitch"] for r in rows]
    print(f"\n[RINGKASAN] {len(rows)} baris | pitch median={statistics.median(pt):.2f} "
          f"| gyro_var median={statistics.median(gv):.4f} min={min(gv):.4f} max={max(gv):.4f}")

    if args.cek:
        print("[CEK] Mode cek: data tidak disimpan. Kirim angka gyro_var di atas ke tim.")
        return

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    with out.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if new_file:
            w.writeheader()
        w.writerows(rows)
    print(f"[SAVE] {len(rows)} baris ditambahkan ke {out}")


if __name__ == "__main__":
    main()
