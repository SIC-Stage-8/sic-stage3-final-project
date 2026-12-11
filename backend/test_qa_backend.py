"""Automated QA verification for Key's backend tasks (TC-09, TC-10, TC-11)."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend import bridge as bridge_mod
from backend.gemini_coach import GeminiCoach


class TestBackendQA(unittest.TestCase):
    def test_tc09_sensor_to_prediction_and_csv_log(self) -> None:
        """TC-09: Sensor payload produces prediction with matching seq, NTP ts, and CSV log."""
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_log = Path(tmpdir) / "demo_log.csv"
            with patch.object(bridge_mod, "LOG_PATH", temp_log):
                svc = bridge_mod.BridgeService()
                svc.client = MagicMock()
                svc._maybe_dispatch_advice = MagicMock()

                msg = MagicMock()
                msg.payload = json.dumps(
                    {
                        "device_id": "ergoguard-01",
                        "seq": 128,
                        "ts": 0,  # Simulate ESP32 without NTP -> bridge fills epoch NTP
                        "pitch": -22.1,
                        "roll": -5.5,
                        "accel_mag": 1.016,
                        "gyro_var": 0.8,
                    }
                ).encode("utf-8")

                svc._on_message(svc.client, None, msg)

                svc.client.publish.assert_called_once()
                topic, raw_pred = svc.client.publish.call_args.args[:2]
                pred = json.loads(raw_pred)
                self.assertEqual(topic, "ergoguard/ergoguard-01/prediction")
                self.assertEqual(pred["seq"], 128)
                self.assertEqual(pred["label"], "Membungkuk_Ringan")
                self.assertGreaterEqual(pred["ts"], 1_700_000_000)

                with temp_log.open("r", encoding="utf-8") as f:
                    rows = list(csv.reader(f))
                self.assertEqual(len(rows), 2)
                self.assertEqual(rows[1][2], "128")
                self.assertEqual(rows[1][7], "Membungkuk_Ringan")

    def test_tc10_ideal_local_and_cooldown(self) -> None:
        """TC-10: Ideal skips Gemini API (source='lokal') and cooldown throttles rapid changes."""
        coach = GeminiCoach(api_key="dummy-key", cooldown_sec=20.0)
        res_ideal = coach.generate_advice("Ideal", 0.95, 6.4, -1.8, 1.01, 0.14)
        self.assertEqual(res_ideal["source"], "lokal")
        self.assertEqual(res_ideal["status"], "ok")
        self.assertFalse(coach.should_generate("Ideal"))

        # First non-Ideal after Ideal passes cooldown (last_api_call_ts == 0)
        self.assertTrue(coach.should_generate("Membungkuk_Ringan", now=100.0))
        coach._last_api_call_ts = 100.0
        coach._last_label = "Membungkuk_Ringan"

        # 5 seconds later (< 20s cooldown) -> throttled
        self.assertFalse(coach.should_generate("Membungkuk_Ekstrem", now=105.0))
        # 21 seconds later (>= 20s cooldown) -> allowed
        self.assertTrue(coach.should_generate("Membungkuk_Ekstrem", now=121.0))

    def test_tc11_fallback_error_resilience(self) -> None:
        """TC-11: When Gemini fails/unavailable, returns status='error' cleanly without crashing."""
        coach = GeminiCoach(api_key="dummy-invalid-key", cooldown_sec=15.0)
        with patch("urllib.request.urlopen", side_effect=TimeoutError("simulated timeout")):
            res = coach.generate_advice("Membungkuk_Ekstrem", 0.94, 38.7, -8.1, 1.03, 0.19)
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["explanation"], "")
        self.assertEqual(res["recommendations"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
