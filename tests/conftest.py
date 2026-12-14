"""Konfigurasi global pytest agar seluruh pengujian tetap 100% offline."""

import pytest


@pytest.fixture(autouse=True)
def _disable_live_telegram_notifications(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Pastikan test tidak pernah mengirim notifikasi Telegram sungguhan meskipun
    file `.env` lokal menyimpan token & chat ID aktif.
    """
    monkeypatch.setenv("TELEGRAM_NOTIFICATIONS_ENABLED", "false")
