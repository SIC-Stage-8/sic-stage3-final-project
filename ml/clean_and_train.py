"""
ErgoGuard AI - Data Cleansing & Training (PIC: Vincentius)

Alur (sesuai SOP Panduan Teknis per PIC):
  1. Load data/ergoguard_dataset_raw.csv (dari Danendra)
     kolom: timestamp, session_id, pitch, roll, accel_mag, gyro_var, label
  2. Cleansing: drop NaN, drop duplikat, buang 2-3 baris awal/akhir tiap sesi
     (transisi), hanya simpan 4 label valid.
  3. Simpan data/ergoguard_dataset.csv (5 kolom: pitch, roll, accel_mag, gyro_var, label)
  4. Model ML mengklasifikasi 3 POSTUR: Ideal, Membungkuk_Ringan, Membungkuk_Ekstrem.
     Baris berlabel Sedentary = postur tegak (Ideal) yang diam, sehingga untuk model postur
     dipetakan ke Ideal. Sedentary ditentukan dari DURASI diam oleh ml/sedentary.py,
     sehingga output sistem tetap 4 label.
  5. Split per sesi (StratifiedGroupKFold, ~80/20) + uji Leave-One-Person-Out
  6. Bandingkan RandomForest vs SVM (StandardScaler + SVC)
  7. Cetak classification_report, simpan ml/confusion_matrix.png,
     ml/training_report.txt, dan model terbaik ke ml/ergoguard_model.joblib

Jalankan dari root folder proyek:
    python ml/clean_and_train.py
    python ml/clean_and_train.py --raw data/ergoguard_dataset_raw.csv --trim 3
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.base import clone
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ["pitch", "roll", "accel_mag", "gyro_var"]  # URUTAN WAJIB (kontrak ke Key)
LABELS = ["Ideal", "Membungkuk_Ringan", "Membungkuk_Ekstrem", "Sedentary"]  # label sistem
POSTURES = ["Ideal", "Membungkuk_Ringan", "Membungkuk_Ekstrem"]               # label model ML
sys.path.insert(0, str(Path(__file__).resolve().parent))
from excluded import EXCLUDED_SESSIONS  # noqa: E402  (sesi pelanggar protokol + alasannya)

REQUIRED_RAW = ["timestamp", "session_id", *FEATURES, "label"]
MIN_ROWS = 240        # TC-07
MIN_PER_CLASS = 60    # Goals PIC
TARGET_ACC = 0.90     # TC-08


def load_raw(path: Path) -> pd.DataFrame:
    if not path.exists():
        sys.exit(
            f"[ERROR] File {path} tidak ditemukan.\n"
            "        Minta CSV mentah ke Danendra dan taruh di data/ergoguard_dataset_raw.csv"
        )
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED_RAW if c not in df.columns]
    if missing:
        sys.exit(f"[ERROR] Kolom wajib hilang di CSV mentah: {missing}")
    print(f"[RAW] {len(df)} baris, kolom: {list(df.columns)}")
    if len(df) < MIN_ROWS:
        print(f"[WARN] Data mentah < {MIN_ROWS} baris (TC-07 belum terpenuhi)")
    return df


def clean(df: pd.DataFrame, trim: int, exclude: dict[str, str]) -> pd.DataFrame:
    df = df.copy()
    sid = df["session_id"].astype(str).str.strip()
    for s, reason in exclude.items():
        n = int((sid == s).sum())
        if n:
            print(f"[BUANG SESI] {s} ({n} baris): {reason}")
    df = df[~sid.isin(exclude)]
    n0 = len(df)
    df["label"] = df["label"].astype(str).str.strip()
    for c in FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    df = df.dropna(subset=REQUIRED_RAW)
    n_nan = n0 - len(df)

    n1 = len(df)
    df = df.drop_duplicates(subset=["session_id", *FEATURES, "label"])
    n_dup = n1 - len(df)

    n2 = len(df)
    df = df[df["label"].isin(LABELS)]
    n_lbl = n2 - len(df)

    # Buang baris transisi di awal & akhir tiap sesi (saat orang baru mulai/berhenti pose)
    n3 = len(df)
    df = df.sort_values(["session_id", "timestamp"])
    if trim > 0:
        pos = df.groupby("session_id").cumcount()
        size = df.groupby("session_id")["label"].transform("size")
        df = df[(pos >= trim) & (pos < size - trim)]
    n_trim = n3 - len(df)

    print(
        f"[CLEAN] NaN: -{n_nan} | duplikat: -{n_dup} | label tidak valid: -{n_lbl} | "
        f"trim {trim} baris awal/akhir sesi: -{n_trim} -> {len(df)} baris bersih"
    )
    return df.reset_index(drop=True)


def evaluate(name, model, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    acc = accuracy_score(y_te, pred)
    f1 = f1_score(y_te, pred, average="macro", labels=POSTURES, zero_division=0)
    cm = confusion_matrix(y_te, pred, labels=POSTURES)
    i_ideal, i_eks = POSTURES.index("Ideal"), POSTURES.index("Membungkuk_Ekstrem")
    crit = int(cm[i_ideal, i_eks] + cm[i_eks, i_ideal])
    print(f"[{name}] accuracy={acc:.4f} | F1-macro={f1:.4f} | salah Ideal<->Ekstrem={crit}")
    return {"name": name, "model": model, "pred": pred, "acc": acc, "f1": f1, "cm": cm, "crit": crit}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "ergoguard_dataset_raw.csv"))
    ap.add_argument("--clean-out", default=str(ROOT / "data" / "ergoguard_dataset.csv"))
    ap.add_argument("--model-out", default=str(ROOT / "ml" / "ergoguard_model.joblib"))
    ap.add_argument("--trim", type=int, default=2, help="baris dibuang di awal & akhir tiap sesi (2-3)")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ganti-dengan", default=None,
                    help="CSV rekaman ulang; label yang ada di file ini menggantikan label yang sama di data lama")
    ap.add_argument("--tanpa-buang-sesi", action="store_true",
                    help="jangan buang sesi pelanggar protokol (EXCLUDED_SESSIONS)")
    args = ap.parse_args()

    raw = load_raw(Path(args.raw))
    if args.ganti_dengan:
        new = load_raw(Path(args.ganti_dengan))
        ganti = sorted(new["label"].astype(str).str.strip().unique())
        raw = pd.concat([raw[~raw["label"].astype(str).str.strip().isin(ganti)], new], ignore_index=True)
        print(f"[GABUNG] label {ganti} diganti dengan data dari {args.ganti_dengan} -> {len(raw)} baris")
    df = clean(raw, args.trim, {} if args.tanpa_buang_sesi else EXCLUDED_SESSIONS)

    # ---- distribusi kelas & sesi ----
    print("\n[DISTRIBUSI] jumlah baris per kelas:")
    counts = df["label"].value_counts().reindex(LABELS, fill_value=0)
    print(counts.to_string())
    print(f"[DISTRIBUSI] jumlah sesi: {df['session_id'].nunique()}")
    low = counts[counts < MIN_PER_CLASS]
    if len(low):
        print(f"[WARN] Kelas dengan < {MIN_PER_CLASS} baris: {list(low.index)}")

    # ---- simpan dataset bersih 5 kolom (TC-07) ----
    out_clean = Path(args.clean_out)
    out_clean.parent.mkdir(parents=True, exist_ok=True)
    df[[*FEATURES, "label"]].to_csv(out_clean, index=False)
    print(f"[SAVE] {out_clean} ({len(df)} baris, 5 kolom)")

    # ---- split per sesi (anti-leakage) ----
    # Target model = postur. Sedentary (tegak + diam) -> Ideal; Sedentary dideteksi dari durasi.
    X, groups = df[FEATURES], df["session_id"]
    y = df["label"].replace({"Sedentary": "Ideal"})
    print("[TARGET MODEL] 3 postur:", y.value_counts().reindex(POSTURES).to_dict())
    # StratifiedGroupKFold: split per sesi (anti-leakage) DAN setiap kelas pasti ada di data uji.
    # GroupShuffleSplit biasa bisa membuat satu kelas hilang dari data uji jika sesi per kelas sedikit.
    # jumlah fold dibatasi jumlah sesi terkecil per kelas, supaya tiap fold uji memuat semua kelas
    min_sess = int(df.assign(y=y).groupby("y")["session_id"].nunique().min())
    n_splits = max(2, min(round(1 / args.test_size), min_sess))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)
    tr_idx, te_idx = next(sgkf.split(X, y, groups))
    X_tr, X_te, y_tr, y_te = X.iloc[tr_idx], X.iloc[te_idx], y.iloc[tr_idx], y.iloc[te_idx]
    overlap = set(groups.iloc[tr_idx]) & set(groups.iloc[te_idx])
    print(f"\n[SPLIT] train={len(X_tr)} test={len(X_te)} | sesi bocor train/test: {len(overlap)}")
    missing_te = [l for l in POSTURES if l not in set(y_te)]
    if missing_te:
        print(f"[WARN] Kelas tidak ada di data uji: {missing_te}. Tambah sesi atau ganti --seed.")

    # ---- bandingkan model ----
    models = {
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=args.seed),
        "SVM": Pipeline([("scaler", StandardScaler()),
                         ("svc", SVC(probability=True, random_state=args.seed))]),
    }
    results = [evaluate(n, m, X_tr, y_tr, X_te, y_te) for n, m in models.items()]
    # Prioritas: error kritis Ideal<->Ekstrem paling sedikit, lalu akurasi, lalu F1
    best = sorted(results, key=lambda r: (r["crit"], -r["acc"], -r["f1"]))[0]
    print(f"\n[TERPILIH] {best['name']}")

    # ---- uji generalisasi ke orang baru: Leave-One-Person-Out ----
    # session_id berformat <nama>_<kelas>_<sN>; seluruh data 1 orang bergiliran jadi data uji.
    person = df["session_id"].astype(str).str.split("_").str[0]
    lopo_txt = ""
    if person.nunique() >= 2:
        lopo_pred = cross_val_predict(clone(best["model"]), X, y, groups=person, cv=LeaveOneGroupOut())
        lopo_acc = accuracy_score(y, lopo_pred)
        per = {p: round(accuracy_score(y[person == p], lopo_pred[person == p]), 3)
               for p in sorted(person.unique())}
        lopo_txt = (f"Leave-One-Person-Out ({person.nunique()} orang): accuracy={lopo_acc:.4f} | per orang: {per}\n"
                    + np.array2string(confusion_matrix(y, lopo_pred, labels=POSTURES)))
        print("[LOPO] " + lopo_txt)

    report = classification_report(y_te, best["pred"], labels=POSTURES, digits=4, zero_division=0)
    print(report)

    # ---- confusion matrix ----
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(best["cm"], annot=True, fmt="d", cmap="Blues",
                xticklabels=POSTURES, yticklabels=POSTURES, cbar=False, ax=ax)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(f"Confusion Matrix - {best['name']} (acc {best['acc']:.2%})")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    cm_path = ROOT / "ml" / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    print(f"[SAVE] {cm_path}")

    # ---- simpan model ----
    # Setelah dievaluasi, model final dilatih ulang dengan SELURUH data bersih
    final_model = clone(best["model"]).fit(X, y)
    joblib.dump(final_model, args.model_out)
    print(f"[SAVE] {args.model_out}")

    # ---- laporan teks untuk dokumen tim ----
    lines = [
        "ErgoGuard AI - Hasil Training",
        f"Data mentah: {len(raw)} baris | data bersih: {len(df)} baris | sesi: {df['session_id'].nunique()}",
        "Sesi dibuang (pelanggaran protokol): "
        + ("tidak ada" if args.tanpa_buang_sesi else "; ".join(f"{k} -> {v}" for k, v in EXCLUDED_SESSIONS.items())),
        "Distribusi label dataset (bersih):",
        counts.to_string(),
        "Model ML = 3 postur (Sedentary dipetakan ke Ideal); Sedentary ditentukan dari durasi diam (ml/sedentary.py).",
        f"Split per sesi: train={len(X_tr)} test={len(X_te)} (sesi bocor: {len(overlap)})",
        "",
        "Perbandingan model:",
    ]
    for r in results:
        lines.append(f"  {r['name']:<13} accuracy={r['acc']:.4f}  F1-macro={r['f1']:.4f}  Ideal<->Ekstrem={r['crit']}")
    lines += [f"\nModel terpilih: {best['name']}", "", report,
              "Confusion matrix (baris=aktual, kolom=prediksi, urutan: " + ", ".join(POSTURES) + "):",
              np.array2string(best["cm"]), "", lopo_txt,
              "\nModel final (.joblib) dilatih ulang dengan seluruh data bersih."]
    status = "LULUS" if best["acc"] >= TARGET_ACC and best["crit"] == 0 else "BELUM LULUS"
    lines.append(f"\nTC-08: {status} (split per sesi: accuracy {best['acc']:.2%}, target >= {TARGET_ACC:.0%} "
                 f"dan 0 salah Ideal<->Ekstrem)")
    (ROOT / "ml" / "training_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"[SAVE] {ROOT / 'ml' / 'training_report.txt'}")
    print(f"\nTC-08: {status}")


if __name__ == "__main__":
    main()
