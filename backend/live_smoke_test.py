"""One-command live MQTT smoke test for Key (verifies broker + bridge + advice)."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.bridge import BridgeService
from backend.mqtt_config import create_mqtt_client, load_mqtt_settings


def main() -> int:
    settings = load_mqtt_settings()
    print(f"[LIVE TEST] Broker={settings.broker}:{settings.port} TLS={settings.use_tls}")

    # Start BridgeService in background thread
    svc = BridgeService()
    bridge_thread = threading.Thread(target=svc.run, daemon=True)
    bridge_thread.start()
    time.sleep(2.0)

    received_preds: list[dict] = []
    received_advices: list[dict] = []
    done_event = threading.Event()

    tester = create_mqtt_client(f"ergoguard-smoketest-{int(time.time())}", settings)

    def on_connect(c, userdata, flags, reason_code, properties=None):
        c.subscribe(settings.topic("prediction"), qos=1)
        c.subscribe(settings.topic("advice"), qos=1)

    def on_message(c, userdata, msg):
        data = json.loads(msg.payload.decode("utf-8"))
        if msg.topic.endswith("/prediction"):
            received_preds.append(data)
            print("[LIVE <- PRED]", data)
        elif msg.topic.endswith("/advice"):
            received_advices.append(data)
            print("[LIVE <- ADVICE]", data)
        if len(received_preds) >= 2 and len(received_advices) >= 2:
            done_event.set()

    tester.on_connect = on_connect
    tester.on_message = on_message
    tester.connect(settings.broker, settings.port, keepalive=30)
    tester.loop_start()
    time.sleep(1.5)

    test_frames = [
        {"device_id": settings.device_id, "seq": 9001, "ts": int(time.time()), "pitch": 6.4, "roll": -1.8, "accel_mag": 1.01, "gyro_var": 0.14},
        {"device_id": settings.device_id, "seq": 9002, "ts": int(time.time()), "pitch": 38.7, "roll": -8.1, "accel_mag": 1.03, "gyro_var": 0.19},
    ]
    for frame in test_frames:
        tester.publish(settings.topic("sensor"), json.dumps(frame), qos=1)
        print("[LIVE -> SENSOR]", frame)
        time.sleep(1.0)

    done_event.wait(timeout=12.0)

    tester.loop_stop()
    tester.disconnect()
    svc.executor.shutdown(wait=False)
    svc.client.disconnect()

    print(f"[SUMMARY] predictions={len(received_preds)}, advices={len(received_advices)}")
    return 0 if len(received_preds) >= 2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
