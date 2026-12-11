"""
ErgoGuard AI - Deteksi Sedentary berbasis durasi

Definisi tim: Sedentary = postur Ideal (tegak) yang TIDAK BERGERAK dalam jangka waktu tertentu.
Informasi "berapa lama diam" tidak ada di satu jendela 2 detik, sehingga tidak bisa dipelajari
model per-jendela. Karena itu:

  label_postur (dari model ML)  +  riwayat gyro_var  ->  label akhir (4 label)

Aturan:
  - Timer berjalan selama model memprediksi "Ideal" DAN median gyro_var
    pada beberapa detik terakhir < ambang (GYRO_STILL).
  - Bila timer >= SEDENTARY_SECONDS -> label akhir = "Sedentary".
  - Timer di-reset saat postur bukan Ideal atau subjek bergerak (median gyro_var >= ambang).

Ambang 0.5 diambil dari dataset: median-bergulir gyro_var sesi Sedentary < 0.5 pada ~72% jendela.
Durasi default 60 detik (cocok untuk demo/video); untuk pemakaian nyata disarankan 30 menit (1800 s).
Bisa diubah lewat env ERGOGUARD_SEDENTARY_SECONDS / ERGOGUARD_GYRO_STILL.
"""
from __future__ import annotations

import os
import statistics
import time
from collections import deque

SEDENTARY_SECONDS = float(os.getenv("ERGOGUARD_SEDENTARY_SECONDS", "60"))
GYRO_STILL = float(os.getenv("ERGOGUARD_GYRO_STILL", "0.5"))
MEDIAN_WINDOW = 10  # jumlah sampel terakhir (1 sampel/detik) untuk median gyro_var


class SedentaryTracker:
    def __init__(self, seconds: float = SEDENTARY_SECONDS, gyro_still: float = GYRO_STILL,
                 median_window: int = MEDIAN_WINDOW):
        self.seconds = seconds
        self.gyro_still = gyro_still
        self.gyro_hist: deque[float] = deque(maxlen=median_window)
        self.still_since: float | None = None

    def reset(self):
        self.gyro_hist.clear()
        self.still_since = None

    def update(self, posture: str, gyro_var: float, now: float | None = None) -> str:
        """Masukkan label postur dari model + gyro_var terbaru, kembalikan label akhir (4 label)."""
        now = time.monotonic() if now is None else now
        self.gyro_hist.append(float(gyro_var))
        still = statistics.median(self.gyro_hist) < self.gyro_still

        if posture == "Ideal" and still:
            if self.still_since is None:
                self.still_since = now
            if now - self.still_since >= self.seconds:
                return "Sedentary"
        else:
            self.still_since = None
        return posture

    def still_seconds(self, now: float | None = None) -> float:
        """Lama diam saat ini (detik) - berguna untuk ditampilkan di dashboard."""
        if self.still_since is None:
            return 0.0
        return (time.monotonic() if now is None else now) - self.still_since
