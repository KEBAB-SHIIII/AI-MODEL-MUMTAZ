"""
Konfigurasi Environment untuk Push Notifikasi Operasional Telegram.

Memuat `.env` di root proyek (jika ada) tanpa menimpa environment variable OS / Docker
yang sudah di-set lebih dulu (`override=False`).
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent
ENV_FILE_PATH = BASE_DIR / ".env"

TELEGRAM_API_BASE_URL = "https://api.telegram.org"
DEFAULT_ADMIN_DASHBOARD_URL = "https://app.mumtazbimbel.web.id/login/admin"

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}

load_dotenv(dotenv_path=ENV_FILE_PATH, override=False)


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    return default


def _parse_chat_ids(raw: str | None) -> tuple[str, ...]:
    if not raw or not raw.strip():
        return ()
    result: list[str] = []
    seen: set[str] = set()
    for item in raw.split(","):
        cleaned = item.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        result.append(cleaned)
    return tuple(result)


def _parse_float_env(
    name: str, default: float, min_value: float, max_value: float
) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw.strip())
    except ValueError:
        return default
    return max(min_value, min(max_value, parsed))


@dataclass(frozen=True)
class TelegramSettings:
    """Pengaturan bot & tujuan push notifikasi operasional Telegram."""

    enabled: bool
    bot_token: str
    chat_ids: tuple[str, ...]
    admin_dashboard_url: str
    timeout_seconds: float

    @property
    def is_configured(self) -> bool:
        return self.enabled and bool(self.bot_token) and bool(self.chat_ids)


def get_telegram_settings() -> TelegramSettings:
    """Membaca konfigurasi terbaru notifikasi Telegram dari environment variables."""
    enabled = _parse_bool_env("TELEGRAM_NOTIFICATIONS_ENABLED", default=True)
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_ids = _parse_chat_ids(os.getenv("TELEGRAM_ADMIN_CHAT_ID"))
    admin_dashboard_url = (
        os.getenv("TELEGRAM_ADMIN_DASHBOARD_URL", "").strip()
        or DEFAULT_ADMIN_DASHBOARD_URL
    )
    timeout_seconds = _parse_float_env(
        "TELEGRAM_TIMEOUT_SECONDS", default=8.0, min_value=1.0, max_value=20.0
    )

    return TelegramSettings(
        enabled=enabled,
        bot_token=bot_token,
        chat_ids=chat_ids,
        admin_dashboard_url=admin_dashboard_url,
        timeout_seconds=timeout_seconds,
    )
