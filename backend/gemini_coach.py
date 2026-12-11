"""Async-friendly Gemini API coach module for ErgoGuard AI.

Implements Contract v0.2 & Appendix A:
- Skips API calls for `Ideal` posture (`source="lokal"`).
- Triggers only when label changes and cooldown (15-30s) has elapsed.
- Uses compact 1-line prompt, `thinkingLevel="MINIMAL"`, `maxOutputTokens=180`.
- Enforces 4s timeout per request and max 10s total across the fallback chain.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
]

SYSTEM_INSTRUCTION = (
    "Asisten ergonomi. Label ML final dan tidak boleh diubah. "
    "Jawab singkat bahasa Indonesia, non-medis, jangan mengarang angka. "
    "Output JSON dengan key explanation (1 kalimat) dan recommendations (array 2 saran singkat)."
)

PER_REQUEST_TIMEOUT_SEC = 4.0
TOTAL_FALLBACK_BUDGET_SEC = 10.0

LOCAL_IDEAL_ADVICE = {
    "source": "lokal",
    "status": "ok",
    "explanation": "Postur duduk Anda berada dalam rentang tegak ergonomis.",
    "recommendations": [
        "Pertahankan posisi punggung tegak dan bahu rileks.",
        "Lakukan peregangan ringan setiap 30–45 menit.",
    ],
}


class GeminiCoach:
    """Rate-limited Gemini advice generator with fallback and local Ideal response."""

    def __init__(
        self,
        api_key: str | None = None,
        cooldown_sec: float = 20.0,
        cooldown_s: float | None = None,
    ) -> None:
        self.api_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        if cooldown_s is not None:
            self.cooldown_sec = max(0.0, float(cooldown_s))
        else:
            self.cooldown_sec = max(15.0, float(cooldown_sec))
        self._last_label: str | None = None
        self._last_api_call_ts: float = 0.0

    def advise(
        self,
        device_id: str,
        label: str,
        confidence: float,
        features: dict[str, Any],
    ) -> dict[str, Any]:
        """Dashboard compatibility wrapper returning `{'advice': str, 'source': str}`."""
        res = self.generate_advice(
            label=label,
            confidence=confidence,
            pitch=float(features.get("pitch", 0.0)),
            roll=float(features.get("roll", 0.0)),
            accel_mag=float(features.get("accel_mag", 1.0)),
            gyro_var=float(features.get("gyro_var", 0.0)),
        )
        if res.get("status") == "ok":
            recs = " ".join(f"- {r}" for r in res.get("recommendations", []))
            advice_text = f"{res.get('explanation', '')} {recs}".strip()
        else:
            advice_text = "Saran Gemini sedang tidak tersedia. Fokus perbaiki postur duduk sesuai indikator perangkat."
        return {
            "device_id": device_id,
            "label": label,
            "source": res.get("source", "lokal"),
            "status": res.get("status", "ok"),
            "advice": advice_text,
        }

    def should_generate(self, label: str, now: float | None = None) -> bool:
        """Return True if label changed and (for non-Ideal) cooldown has passed."""
        current = now if now is not None else time.monotonic()
        if label == self._last_label:
            return False
        if label == "Ideal":
            return True
        return (current - self._last_api_call_ts) >= self.cooldown_sec

    def generate_advice(
        self,
        label: str,
        confidence: float,
        pitch: float,
        roll: float,
        accel_mag: float,
        gyro_var: float,
    ) -> dict[str, Any]:
        """Generate structured advice payload (`source`, `status`, `explanation`, `recommendations`)."""
        self._last_label = label

        if label == "Ideal":
            return dict(LOCAL_IDEAL_ADVICE)

        if not self.api_key or self.api_key.startswith("isi_"):
            return self._error_result("GEMINI_API_KEY belum diisi")

        self._last_api_call_ts = time.monotonic()
        prompt_line = (
            f"label={label}, conf={confidence:.2f}, pitch={pitch:.1f}, "
            f"roll={roll:.1f}, accel={accel_mag:.2f}, gyro_var={gyro_var:.2f}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
            "contents": [{"parts": [{"text": prompt_line}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "maxOutputTokens": 180,
                "temperature": 0.3,
                "thinkingConfig": {"thinkingLevel": "MINIMAL"},
            },
        }
        encoded_body = json.dumps(payload).encode("utf-8")

        deadline = time.monotonic() + TOTAL_FALLBACK_BUDGET_SEC
        last_error = "Unknown error"

        for model_name in FALLBACK_MODELS:
            remaining = deadline - time.monotonic()
            if remaining <= 0.5:
                last_error = "Total fallback budget (10s) exceeded"
                break

            req_timeout = min(PER_REQUEST_TIMEOUT_SEC, remaining)
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent"
            )
            req = urllib.request.Request(
                url,
                data=encoded_body,
                headers={
                    "Content-Type": "application/json",
                    "X-goog-api-key": self.api_key,
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                parsed = self._parse_candidate_json(raw)
                return {
                    "source": "gemini",
                    "status": "ok",
                    "model_used": model_name,
                    "explanation": parsed["explanation"],
                    "recommendations": parsed["recommendations"],
                }
            except urllib.error.HTTPError as err:
                last_error = f"{model_name}: HTTP {err.code}"
                # Auth/permission errors won't recover on another model
                if err.code in (400, 401, 403):
                    break
            except Exception as err:  # timeout, URLError, JSONDecodeError, etc.
                last_error = f"{model_name}: {err}"

        return self._error_result(last_error)

    @staticmethod
    def _parse_candidate_json(api_response: dict[str, Any]) -> dict[str, Any]:
        text = api_response["candidates"][0]["content"]["parts"][0]["text"]
        data = json.loads(text)
        explanation = str(data.get("explanation", "")).strip()
        recs_raw = data.get("recommendations", [])
        recommendations = [str(item).strip() for item in recs_raw if str(item).strip()][:3]
        if not explanation:
            raise ValueError("Empty explanation in Gemini response")
        return {"explanation": explanation, "recommendations": recommendations}

    @staticmethod
    def _error_result(reason: str) -> dict[str, Any]:
        return {
            "source": "gemini",
            "status": "error",
            "error_detail": reason,
            "explanation": "",
            "recommendations": [],
        }
