"""MQTT <-> ML <-> Gemini bridge for ErgoGuard AI.

Flow:
1. Subscribe to `ergoguard/{device_id}/sensor`.
2. Validate 4 features -> run `ml_inference.predict()`.
3. Immediately publish `ergoguard/{device_id}/prediction` (never blocked by Gemini).
4. Append inference record to `backend/ergoguard_demo_log.csv`.
5. In a background thread, trigger `GeminiCoach` when label changes (+ cooldown).
"""

from __future__ import annotations

import csv
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.gemini_coach import GeminiCoach
from backend.mqtt_config import create_mqtt_client, load_mqtt_settings
from ml.ml_inference import predict

LOG_PATH = Path(__file__).resolve().parent / "ergoguard_demo_log.csv"
LOG_HEADER = [
    "ts",
    "device_id",
    "seq",
    "pitch",
    "roll",
    "accel_mag",
    "gyro_var",
    "label",
    "confidence",
]


class BridgeService:
    """Connects MQTT telemetry, ML inference, CSV logging, and async Gemini advice."""

    def __init__(self) -> None:
        self.settings = load_mqtt_settings()
        cooldown = float(__import__("os").getenv("GEMINI_COOLDOWN_SEC", "20"))
        self.coach = GeminiCoach(cooldown_sec=cooldown)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gemini")
        self._csv_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._last_dispatched_label: str | None = None
        self._last_gemini_dispatch_ts: float = 0.0
        self._in_flight = False

        self.client = create_mqtt_client(
            client_id=f"ergoguard-bridge-{int(time.time())}",
            settings=self.settings,
        )
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self._ensure_log_header()

    @staticmethod
    def _ensure_log_header() -> None:
        if not LOG_PATH.exists():
            with LOG_PATH.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(LOG_HEADER)

    def _append_log(self, row: list) -> None:
        with self._csv_lock:
            with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(row)

    def _on_connect(self, client, userdata, flags, reason_code, properties=None) -> None:
        sensor_topic = self.settings.topic("sensor")
        client.subscribe(sensor_topic, qos=1)
        print(f"[BRIDGE] Connected ({reason_code}). Subscribed to {sensor_topic}")

    def _on_message(self, client, userdata, msg) -> None:
        try:
            data = json.loads(msg.payload.decode("utf-8"))
            device_id = str(data.get("device_id", self.settings.device_id))
            seq = int(data["seq"])
            # Fallback to server epoch seconds if ESP32 hasn't synced NTP yet
            raw_ts = int(data.get("ts", 0))
            ts = raw_ts if raw_ts >= 1_700_000_000 else int(time.time())

            pitch = float(data["pitch"])
            roll = float(data["roll"])
            accel_mag = float(data["accel_mag"])
            gyro_var = float(data["gyro_var"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as err:
            print(f"[BRIDGE] Invalid sensor payload ignored: {err}")
            return

        label, confidence, model_version = predict(pitch, roll, accel_mag, gyro_var)
        pred_ts = int(time.time())
        pred_payload = {
            "device_id": device_id,
            "seq": seq,
            "ts": pred_ts,
            "label": label,
            "confidence": confidence,
            "model_version": model_version,
        }
        client.publish(self.settings.topic("prediction"), json.dumps(pred_payload), qos=1)
        print(
            f"[ML] seq={seq} pitch={pitch:.1f} roll={roll:.1f} gyro_var={gyro_var:.2f} "
            f"-> {label} ({confidence:.2f}, {model_version})"
        )

        self._append_log([ts, device_id, seq, pitch, roll, accel_mag, gyro_var, label, confidence])
        self._maybe_dispatch_advice(device_id, seq, label, confidence, pitch, roll, accel_mag, gyro_var)

    def _maybe_dispatch_advice(
        self,
        device_id: str,
        seq: int,
        label: str,
        confidence: float,
        pitch: float,
        roll: float,
        accel_mag: float,
        gyro_var: float,
    ) -> None:
        now = time.monotonic()
        with self._state_lock:
            if label == self._last_dispatched_label:
                return
            if label != "Ideal":
                if self._in_flight:
                    return
                if (now - self._last_gemini_dispatch_ts) < self.coach.cooldown_sec:
                    return
                self._last_gemini_dispatch_ts = now
                self._in_flight = True
            self._last_dispatched_label = label

        self.executor.submit(
            self._run_advice_worker,
            device_id,
            seq,
            label,
            confidence,
            pitch,
            roll,
            accel_mag,
            gyro_var,
        )

    def _run_advice_worker(
        self,
        device_id: str,
        seq: int,
        label: str,
        confidence: float,
        pitch: float,
        roll: float,
        accel_mag: float,
        gyro_var: float,
    ) -> None:
        try:
            result = self.coach.generate_advice(label, confidence, pitch, roll, accel_mag, gyro_var)
            advice_payload = {
                "device_id": device_id,
                "seq": seq,
                "ts": int(time.time()),
                "label": label,
                "source": result["source"],
                "status": result["status"],
                "explanation": result["explanation"],
                "recommendations": result["recommendations"],
            }
            self.client.publish(self.settings.topic("advice"), json.dumps(advice_payload), qos=1)
            print(
                f"[ADVICE] seq={seq} label={label} source={result['source']} "
                f"status={result['status']}"
            )
        finally:
            if label != "Ideal":
                with self._state_lock:
                    self._in_flight = False

    def run(self) -> None:
        print(
            f"[BRIDGE] Connecting to {self.settings.broker}:{self.settings.port} "
            f"(TLS={self.settings.use_tls}, device={self.settings.device_id})"
        )
        self.client.connect(self.settings.broker, self.settings.port, keepalive=60)
        try:
            self.client.loop_forever()
        except KeyboardInterrupt:
            print("\n[BRIDGE] Stopping...")
        finally:
            self.executor.shutdown(wait=False)
            self.client.disconnect()


if __name__ == "__main__":
    BridgeService().run()
