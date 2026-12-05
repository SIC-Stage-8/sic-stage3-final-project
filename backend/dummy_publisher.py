"""Dummy ESP32 MQTT publisher for testing bridge.py and Streamlit dashboard."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.mqtt_config import create_mqtt_client, load_mqtt_settings

# Representative samples matching the 4 ErgoGuard AI posture classes
SCENARIOS = [
    ("Ideal", 6.4, -1.8, 1.01, 0.14),
    ("Membungkuk_Ringan", 22.1, 3.4, 0.99, 0.08),
    ("Membungkuk_Ekstrem", 38.7, -8.1, 1.03, 0.19),
    ("Sedentary", 11.2, 0.9, 1.00, 0.005),
]


def main() -> None:
    settings = load_mqtt_settings()
    client = create_mqtt_client(
        client_id=f"ergoguard-dummy-{int(time.time())}",
        settings=settings,
    )

    status_topic = settings.topic("status")
    sensor_topic = settings.topic("sensor")
    pred_topic = settings.topic("prediction")

    # Configure MQTT Last Will just like ESP32 firmware
    client.will_set(status_topic, payload="offline", qos=1, retain=True)

    def on_connect(c, userdata, flags, reason_code, properties=None):
        print(f"[DUMMY] Connected ({reason_code}). Publishing online status...")
        c.publish(status_topic, payload="online", qos=1, retain=True)
        c.subscribe(pred_topic, qos=1)

    def on_message(c, userdata, msg):
        print(f"[DUMMY <- PRED] {msg.payload.decode('utf-8')}")

    client.on_connect = on_connect
    client.on_message = on_message

    print(f"[DUMMY] Connecting to {settings.broker}:{settings.port} (TLS={settings.use_tls})...")
    client.connect(settings.broker, settings.port, keepalive=30)
    client.loop_start()

    seq = 1
    try:
        while True:
            # Stay ~6 seconds per class so cooldown & dashboard transitions are easy to observe
            scenario_name, base_pitch, base_roll, base_acc, base_gvar = SCENARIOS[(seq // 6) % len(SCENARIOS)]
            payload = {
                "device_id": settings.device_id,
                "seq": seq,
                "ts": int(time.time()),
                "pitch": round(base_pitch + random.uniform(-0.8, 0.8), 2),
                "roll": round(base_roll + random.uniform(-0.5, 0.5), 2),
                "accel_mag": round(base_acc + random.uniform(-0.01, 0.01), 2),
                "gyro_var": round(max(0.0, base_gvar + random.uniform(-0.004, 0.004)), 3),
            }
            client.publish(sensor_topic, json.dumps(payload), qos=1)
            print(f"[DUMMY -> SENSOR] ({scenario_name}) {payload}")
            seq += 1
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[DUMMY] Disconnecting cleanly...")
        client.publish(status_topic, payload="offline", qos=1, retain=True)
        time.sleep(0.3)
    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
