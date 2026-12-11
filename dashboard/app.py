"""
ErgoGuard AI - Dashboard (Streamlit)

Mode:
  1. Live MQTT  - data sensor dari ESP32. Prediksi diambil dari bridge (topik prediction), atau
                  dihitung di dashboard dengan model yang sama (bila bridge tidak jalan).
  2. Simulasi   - tanpa MQTT: memutar ulang dataset rekaman asli lewat model -> dashboard tetap
                  berfungsi walau broker/alat mati (syarat guideline).

Tidak ada prediksi if-else / confidence karangan: semua label berasal dari model ML
(3 postur) + modul durasi Sedentary. Jika model tidak ada, dashboard menampilkan error.

    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

import config  # noqa: E402
from gemini_coach import GeminiCoach  # noqa: E402
from ml.excluded import EXCLUDED_SESSIONS  # noqa: E402
from ml.sedentary import SEDENTARY_SECONDS, SedentaryTracker  # noqa: E402

st.set_page_config(page_title="ErgoGuard AI Dashboard", page_icon="🛡️", layout="wide")

LABELS = ["Ideal", "Membungkuk_Ringan", "Membungkuk_Ekstrem", "Sedentary"]
STYLE = {
    "Ideal": ("#2ecc71", "✅", "Postur ideal, pertahankan"),
    "Membungkuk_Ringan": ("#f1c40f", "⚠️", "Mulai membungkuk, luruskan punggung"),
    "Membungkuk_Ekstrem": ("#e74c3c", "🚨", "Membungkuk ekstrem, segera perbaiki postur"),
    "Sedentary": ("#3498db", "🪑", "Terlalu lama diam, saatnya bergerak"),
}
COLOR_MAP = {k: v[0] for k, v in STYLE.items()}
MAX_HISTORY = 3600


# ---------------- model ----------------
@st.cache_resource
def load_model():
    try:
        from ml.ml_inference import predict_posture
        return predict_posture, None
    except Exception as e:  # model tidak ada / rusak
        return None, str(e)


predict_posture, model_error = load_model()


# ---------------- MQTT worker ----------------
@st.cache_resource
def mqtt_worker(host: str, port: int, user: str, password: str, tls: bool, device_id: str):
    import paho.mqtt.client as mqtt

    state = {"connected": False, "esp_status": "unknown", "error": None,
             "sensor": deque(maxlen=5000), "prediction": deque(maxlen=5000), "advice": deque(maxlen=200)}
    t = {k: f"ergoguard/{device_id}/{k}" for k in ("sensor", "prediction", "advice", "status")}
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"{device_id}-dash-{int(time.time())}")
    if user.strip():
        c.username_pw_set(user.strip(), password)
    if tls:
        c.tls_set()

    def on_connect(cl, userdata, flags, rc, properties=None):
        state["connected"] = rc == 0
        state["error"] = None if rc == 0 else f"Gagal konek broker: {rc}"
        for name in t.values():
            cl.subscribe(name, qos=1)

    def on_disconnect(cl, userdata, flags, rc, properties=None):
        state["connected"] = False

    def on_message(cl, userdata, msg):
        try:
            raw = msg.payload.decode("utf-8", errors="ignore").strip()
            if msg.topic == t["status"]:
                state["esp_status"] = raw
                return
            data = json.loads(raw)
            data["_rx"] = datetime.now()
            for k in ("sensor", "prediction", "advice"):
                if msg.topic == t[k]:
                    state[k].append(data)
        except Exception as e:
            state["error"] = f"Payload tidak valid: {e}"

    c.on_connect, c.on_disconnect, c.on_message = on_connect, on_disconnect, on_message
    try:
        c.connect(host, int(port), keepalive=60)
        c.loop_start()
    except Exception as e:
        state["error"] = str(e)
    return state


def drain(q: deque) -> list:
    out = []
    while True:
        try:
            out.append(q.popleft())
        except IndexError:
            return out


# ---------------- sidebar ----------------
st.sidebar.title("🛡️ ErgoGuard AI")
mode = st.sidebar.radio("Mode", ["Live MQTT (ESP32)", "Simulasi tanpa MQTT (dataset rekaman)"])
device_id = st.sidebar.text_input("Device ID", value=config.DEVICE_ID)

if mode.startswith("Live"):
    st.sidebar.subheader("📡 Broker MQTT")
    host = st.sidebar.text_input("Host", value=config.MQTT_HOST)
    port = st.sidebar.number_input("Port", value=config.MQTT_PORT)
    tls = st.sidebar.checkbox("TLS", value=config.MQTT_TLS)
    user = st.sidebar.text_input("Username", value=config.MQTT_USER)
    pw = st.sidebar.text_input("Password", type="password", value=config.MQTT_PASS)
    pred_source = st.sidebar.radio("Sumber prediksi",
                                   ["Bridge (topik prediction)", "Model di dashboard"],
                                   index=1 if __import__("os").getenv("PRED_SOURCE", "bridge") == "dashboard" else 0,
                                   help="Pakai 'Model di dashboard' bila bridge.py tidak dijalankan.")
else:
    sim_speed = st.sidebar.slider("Pesan per refresh", 1, 5, 1)

refresh_s = st.sidebar.slider("Interval refresh (detik)", 0.3, 3.0, 1.0, 0.1)
live = st.sidebar.checkbox("Live stream", value=True)
st.sidebar.caption(f"Sedentary = tegak & diam ≥ {SEDENTARY_SECONDS:.0f} detik")
if st.sidebar.button("🗑️ Reset riwayat"):
    for k in ("history", "tracker", "sim_idx", "advice", "coach_result"):
        st.session_state.pop(k, None)
    st.rerun()
st.sidebar.subheader("🔑 Gemini (opsional)")
gemini_key = st.sidebar.text_input("GEMINI_API_KEY", type="password",
                                   value=__import__("os").getenv("GEMINI_API_KEY", ""))

# ---------------- state ----------------
ss = st.session_state
if ss.get("mode") != mode:
    for k in ("history", "tracker", "sim_idx", "advice"):
        ss.pop(k, None)
    ss.mode = mode
ss.setdefault("history", pd.DataFrame())
ss.setdefault("tracker", SedentaryTracker())
ss.setdefault("sim_idx", 0)
ss.setdefault("advice", None)

if predict_posture is None:
    st.error(f"Model ML tidak bisa dimuat (ml/ergoguard_model.joblib). Dashboard tidak membuat prediksi "
             f"tanpa model. Detail: {model_error}")
    st.stop()


def local_predict(f: dict, now: float | None = None) -> tuple[str, float, str, float]:
    posture, conf = predict_posture(f["pitch"], f["roll"], f["accel_mag"], f["gyro_var"])
    label = ss.tracker.update(posture, f["gyro_var"], now=now)
    return label, conf, posture, round(ss.tracker.still_seconds(now), 1)


new_rows, mstate = [], None
if mode.startswith("Live"):
    mstate = mqtt_worker(host, int(port), user, pw, tls, device_id)
    sensors = drain(mstate["sensor"])
    preds = drain(mstate["prediction"])
    for a in drain(mstate["advice"]):
        ss.advice = a
    if pred_source.startswith("Bridge"):
        for p in preds:
            # hanya terima prediksi dari bridge.py (punya field "label" & "posture");
            # pesan format lama dari publisher lain di topik yang sama diabaikan agar tidak tercampur
            lab = p.get("label")
            if lab not in LABELS or "posture" not in p:
                continue
            new_rows.append({"time": p["_rx"], "seq": p.get("seq"), "label": lab, "source": "bridge",
                             "confidence": float(p.get("confidence") or 0), "posture": p.get("posture", "-"),
                             "still_s": p.get("still_s", 0), "sedentary_s": p.get("sedentary_s", SEDENTARY_SECONDS)})
        # tempel nilai sensor (pitch/roll/...) berdasarkan seq
        by_seq = {s.get("seq"): s for s in sensors}
        ss.setdefault("last_sensor", {})
        for s in sensors:
            ss.last_sensor[s.get("seq")] = s
        for r in new_rows:
            s = by_seq.get(r["seq"]) or ss.last_sensor.get(r["seq"], {})
            for k in ("pitch", "roll", "accel_mag", "gyro_var"):
                r[k] = s.get(k)
        if len(ss.last_sensor) > 200:
            ss.last_sensor = dict(list(ss.last_sensor.items())[-100:])
    else:
        for s in sensors:
            f = {k: float(s[k]) for k in ("pitch", "roll", "accel_mag", "gyro_var")}
            label, conf, posture, still = local_predict(f)
            new_rows.append({"time": s["_rx"], "seq": s.get("seq"), "source": "dashboard", **f,
                             "label": label, "confidence": conf, "posture": posture, "still_s": still})
else:
    @st.cache_data
    def load_scenario():
        """Skenario demo dari baris rekaman ASLI: Ideal 20 -> Ringan 20 -> Ekstrem 20 -> tegak diam
        (baris Sedentary) cukup lama agar durasi Sedentary tercapai. 1 baris = 1 detik."""
        df = pd.read_csv(ROOT / "data" / "ergoguard_dataset_raw.csv")
        df = df[~df["session_id"].isin(EXCLUDED_SESSIONS)].sort_values(["session_id", "timestamp"])
        plan = [("Ideal", 20), ("Membungkuk_Ringan", 20), ("Membungkuk_Ekstrem", 20),
                ("Sedentary", int(SEDENTARY_SECONDS) + 30)]
        parts = []
        for lab, n in plan:
            sub = df[df["label"] == lab]
            parts.append(pd.concat([sub] * (n // len(sub) + 1)).head(n))
        return pd.concat(parts).reset_index(drop=True)

    data = load_scenario()
    for _ in range(sim_speed if live else 0):
        r = data.iloc[ss.sim_idx % len(data)]
        if ss.sim_idx % len(data) == 0:
            ss.tracker.reset()  # skenario diulang dari awal
        ss.sim_idx += 1
        f = {k: float(r[k]) for k in ("pitch", "roll", "accel_mag", "gyro_var")}
        label, conf, posture, still = local_predict(f, now=float(ss.sim_idx))  # waktu simulasi: 1 baris = 1 detik
        new_rows.append({"time": datetime.now(), "seq": ss.sim_idx, "source": f"simulasi ({r['session_id']})",
                         **f, "label": label, "confidence": conf, "posture": posture, "still_s": still,
                         "label_asli": r["label"]})

if new_rows:
    ss.history = pd.concat([ss.history, pd.DataFrame(new_rows)], ignore_index=True).tail(MAX_HISTORY)
df = ss.history

# ---------------- render ----------------
st.title(f"🛡️ ErgoGuard AI — Monitor Postur (`{device_id}`)")
if mstate:
    conn = "✅ terhubung" if mstate["connected"] else "⏳ menghubungkan..."
    st.caption(f"Broker {host}:{port} {conn} · ESP32: `{mstate['esp_status']}` · sumber prediksi: {pred_source}")
    if mstate["error"]:
        st.error(mstate["error"])
else:
    st.caption("Mode simulasi: memutar ulang dataset rekaman asli melalui model (tanpa MQTT).")

if df.empty:
    st.info("Menunggu data... (Live: pastikan ESP32/dummy_publisher mengirim ke topik sensor"
            + (", dan bridge.py berjalan" if mstate and pred_source.startswith("Bridge") else "") + ")")
else:
    last = df.iloc[-1]
    label = last["label"]
    color, icon, hint = STYLE.get(label, ("#95a5a6", "❔", ""))
    c1, c2, c3 = st.columns([1.2, 1.2, 1.1])

    def gauge(val, title, rng, steps):
        fig = go.Figure(go.Indicator(mode="gauge+number", value=val if pd.notna(val) else 0,
                                     title={"text": title}, gauge={"axis": {"range": rng}, "steps": steps}))
        fig.update_layout(height=240, margin=dict(t=50, b=10, l=20, r=20))
        return fig

    with c1:
        st.plotly_chart(gauge(last.get("pitch"), "Pitch (°)", [-60, 30],
                              [{"range": [-60, -30], "color": "#e74c3c"}, {"range": [-30, -12], "color": "#f1c40f"},
                               {"range": [-12, 30], "color": "#2ecc71"}]), width="stretch", key="gp")
    with c2:
        st.plotly_chart(gauge(last.get("gyro_var"), "gyro_var (gerak)", [0, 5],
                              [{"range": [0, 0.5], "color": "#d6eaf8"}, {"range": [0.5, 5], "color": "#eafaf1"}]),
                        width="stretch", key="gg")
    with c3:
        st.markdown(
            f"<div style='background:{color}22;border-left:6px solid {color};padding:12px 14px;border-radius:8px'>"
            f"<div style='font-size:1.4em;font-weight:700;color:{color}'>{icon} {label.replace('_', ' ')}</div>"
            f"<div style='opacity:.85'>{hint}</div>"
            f"<div style='opacity:.7;font-size:.85em'>confidence model {float(last['confidence']):.1%} · "
            f"postur model: {last.get('posture')}</div></div>", unsafe_allow_html=True)
        still = float(last.get("still_s") or 0) if pd.notna(last.get("still_s")) else 0.0
        sed_s = last.get("sedentary_s")
        sed_s = float(sed_s) if sed_s is not None and pd.notna(sed_s) else SEDENTARY_SECONDS
        st.metric("Lama diam (tegak)", f"{still:.0f}/{sed_s:.0f} s")
        st.progress(min(still / sed_s, 1.0))
        st.caption(f"seq {last['seq']} · {last['source']}")

    st.markdown("---")
    left, right = st.columns([1.8, 1.2])
    with left:
        st.subheader("📈 Riwayat 60 data terakhir")
        rec = df.tail(60)
        fig = go.Figure()
        fig.add_scatter(x=rec["time"], y=rec["pitch"], mode="lines+markers", name="pitch (°)")
        fig.add_scatter(x=rec["time"], y=rec["roll"], mode="lines", name="roll (°)")
        fig.add_scatter(x=rec["time"], y=rec["gyro_var"], mode="lines", name="gyro_var", yaxis="y2",
                        line=dict(dash="dot"))
        fig.update_layout(height=300, margin=dict(t=10, b=10), yaxis=dict(title="sudut (°)"),
                          yaxis2=dict(title="gyro_var", overlaying="y", side="right", showgrid=False))
        st.plotly_chart(fig, width="stretch", key="gl")
    with right:
        st.subheader("⏱️ Persentase waktu per kelas")
        dist = df["label"].value_counts().reindex(LABELS).dropna().reset_index()
        dist.columns = ["Kelas", "Jumlah"]
        pie = px.pie(dist, values="Jumlah", names="Kelas", hole=0.45, color="Kelas", color_discrete_map=COLOR_MAP)
        pie.update_layout(height=300, margin=dict(t=10, b=10))
        st.plotly_chart(pie, width="stretch", key="gpie")

    if "label_asli" in df.columns:
        sim = df.dropna(subset=["label_asli"])
        acc = (sim["label"] == sim["label_asli"]).mean()
        st.caption(f"Simulasi: kecocokan label prediksi vs label rekaman = {acc:.1%} dari {len(sim)} data "
                   "(Sedentary hanya muncul setelah durasi diam tercapai).")

    # ---------------- AI coach ----------------
    st.markdown("---")
    st.subheader("🧠 AI Ergonomics Coach")
    if ss.advice:
        st.info(f"**Saran terbaru dari bridge** ({ss.advice.get('source')}): {ss.advice.get('advice')}")
    if st.button("Minta saran sekarang"):
        coach = GeminiCoach(api_key=gemini_key, cooldown_s=0)
        feats = {k: float(last[k]) for k in ("pitch", "roll", "accel_mag", "gyro_var") if pd.notna(last.get(k))}
        recent = df[pd.to_datetime(df["time"]) >= datetime.now() - timedelta(minutes=30)]
        res = coach.advise(device_id, label, float(last["confidence"]), feats)
        dist30 = recent["label"].value_counts(normalize=True).mul(100).round(1).to_dict()
        ss.coach_result = f"{res['advice']}\n\n_Sumber: {res['source']} · distribusi 30 menit terakhir (%): {dist30}_"
    if ss.get("coach_result"):
        st.success(ss.coach_result)

    with st.expander("📡 Data terakhir & export CSV"):
        st.dataframe(df.tail(20), width="stretch")
        st.download_button("⬇️ Download log sesi (.csv)", df.to_csv(index=False).encode(), "ergoguard_session_log.csv",
                           "text/csv")

if live:
    time.sleep(refresh_s)
    st.rerun()
