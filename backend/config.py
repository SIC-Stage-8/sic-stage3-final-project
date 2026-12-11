"""Konfigurasi bersama (dibaca dari .env / environment)."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

MQTT_HOST = os.getenv("MQTT_HOST", "broker.hivemq.com")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_USER = os.getenv("MQTT_USER", "")
MQTT_PASS = os.getenv("MQTT_PASS", "")
MQTT_TLS = os.getenv("MQTT_TLS", "0").lower() in ("1", "true", "yes")
DEVICE_ID = os.getenv("DEVICE_ID", "ergoguard-01")


def topic(kind: str, device_id: str = DEVICE_ID) -> str:
    # kind: sensor | prediction | advice | status
    return f"ergoguard/{device_id}/{kind}"


def make_client(client_id: str):
    import paho.mqtt.client as mqtt
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
    if MQTT_USER:
        c.username_pw_set(MQTT_USER, MQTT_PASS)
    if MQTT_TLS:
        c.tls_set()
    return c
