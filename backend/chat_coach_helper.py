"""Interactive AI Ergonomics Coach helper for Streamlit chat (TC-05)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from backend.gemini_coach import FALLBACK_MODELS, PER_REQUEST_TIMEOUT_SEC, TOTAL_FALLBACK_BUDGET_SEC

CHAT_SYSTEM_INSTRUCTION = (
    "Kamu adalah AI Ergonomics Coach untuk aplikasi ErgoGuard AI. "
    "Aturan wajib: (1) Hanya merujuk angka sensor dan label ML aktual yang diberikan di konteks, "
    "jangan mengarang angka baru. (2) Jangan mengubah label prediksi ML. "
    "(3) Jawab singkat dalam bahasa Indonesia yang ramah dan praktis. "
    "(4) Sertakan disclaimer singkat bahwa saran ini bersifat edukasi ergonomis preventif, "
    "bukan diagnosis medis."
)


def ask_ergoguard_coach(question: str, context: dict[str, Any], api_key: str | None = None) -> dict[str, str]:
    """Answer a user's natural-language ergonomics question using live sensor context."""
    clean_q = (question or "").strip()
    if not clean_q:
        return {"status": "error", "answer": "Pertanyaan tidak boleh kosong."}

    key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not key or key.startswith("isi_"):
        return {
            "status": "error",
            "answer": "Layanan AI Coach belum aktif (GEMINI_API_KEY belum dikonfigurasi).",
        }

    ctx_text = (
        f"Konteks sensor aktual: label={context.get('label', 'Tidak diketahui')}, "
        f"confidence={context.get('confidence', '-')}, "
        f"pitch={context.get('pitch', '-')} deg, "
        f"roll={context.get('roll', '-')} deg, "
        f"accel_mag={context.get('accel_mag', '-')}, "
        f"gyro_var={context.get('gyro_var', '-')}, "
        f"ringkasan_30_menit={context.get('history_summary_30m', 'Tidak tersedia')}.\n"
        f"Pertanyaan pengguna: {clean_q}"
    )

    payload = json.dumps(
        {
            "systemInstruction": {"parts": [{"text": CHAT_SYSTEM_INSTRUCTION}]},
            "contents": [{"parts": [{"text": ctx_text}]}],
            "generationConfig": {
                "maxOutputTokens": 280,
                "temperature": 0.4,
                "thinkingConfig": {"thinkingLevel": "MINIMAL"},
            },
        }
    ).encode("utf-8")

    deadline = time.monotonic() + TOTAL_FALLBACK_BUDGET_SEC
    last_err = "Unknown error"

    for model_name in FALLBACK_MODELS:
        remaining = deadline - time.monotonic()
        if remaining <= 0.5:
            last_err = "Timeout total fallback (10 detik) tercapai"
            break
        req_timeout = min(PER_REQUEST_TIMEOUT_SEC, remaining)
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent"
        )
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "X-goog-api-key": key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            answer = raw["candidates"][0]["content"]["parts"][0]["text"].strip()
            return {"status": "ok", "model_used": model_name, "answer": answer}
        except urllib.error.HTTPError as err:
            last_err = f"{model_name}: HTTP {err.code}"
            if err.code in (400, 401, 403):
                break
        except Exception as err:
            last_err = f"{model_name}: {err}"

    return {
        "status": "error",
        "answer": f"Penjelasan AI Coach saat ini tidak tersedia ({last_err}).",
    }
