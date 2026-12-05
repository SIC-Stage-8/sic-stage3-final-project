"""Shared MQTT configuration and client factory for ErgoGuard AI."""

from __future__ import annotations

import os
import ssl
from dataclasses import dataclass
from pathlib import Path

import paho.mqtt.client as mqtt
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class MqttSettings:
    broker: str
    port: int
    use_tls: bool
    username: str
    password: str
    device_id: str

    def topic(self, channel: str) -> str:
        return f"ergoguard/{self.device_id}/{channel}"


def load_mqtt_settings() -> MqttSettings:
    port = int(os.getenv("MQTT_PORT", "1883"))
    use_tls_raw = os.getenv("MQTT_USE_TLS", "").strip().lower()
    use_tls = use_tls_raw in ("1", "true", "yes") if use_tls_raw else (port == 8883)
    return MqttSettings(
        broker=os.getenv("MQTT_BROKER", "broker.emqx.io").strip(),
        port=port,
        use_tls=use_tls,
        username=os.getenv("MQTT_USER", "").strip(),
        password=os.getenv("MQTT_PASS", "").strip(),
        device_id=os.getenv("MQTT_DEVICE_ID", "ergoguard-01").strip(),
    )


def create_mqtt_client(client_id: str, settings: MqttSettings) -> mqtt.Client:
    """Create a configured paho-mqtt Client (supports paho-mqtt v2 and v1)."""
    if hasattr(mqtt, "CallbackAPIVersion"):
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
    else:
        client = mqtt.Client(client_id=client_id)

    if settings.username:
        client.username_pw_set(settings.username, settings.password)

    if settings.use_tls:
        client.tls_set(cert_reqs=ssl.CERT_REQUIRED)

    return client
