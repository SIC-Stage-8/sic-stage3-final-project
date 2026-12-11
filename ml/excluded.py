"""Sesi yang melanggar protokol rekaman -> dibuang saat cleansing (alasan dicatat di laporan)."""
EXCLUDED_SESSIONS = {
    "pak-soni_ideal_s4": "label Ideal tetapi pitch median -17.8 deg (rentang Ideal -5..+8 deg); "
                         "kemungkinan belum kalibrasi / salah label",
    "vincent_sedentary_s5": "label Sedentary (diam tegak) tetapi pitch -16.5 deg berfluktuasi (sd 12.7), "
                            "roll -23.8 deg, gyro_var median 2.4 -> subjek bergerak & membungkuk",
}
