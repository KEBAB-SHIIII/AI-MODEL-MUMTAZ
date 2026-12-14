"""
Pengujian Otomatis Modul Push Notifikasi Operasional Telegram.

Seluruh test berjalan 100% offline menggunakan `httpx.MockTransport` & `monkeypatch`
sehingga tidak mengirim pesan ke server Telegram asli.

Menjalankan seluruh test:
    .\\venv\\Scripts\\pytest.exe -v
"""

import asyncio
import json
import logging

import httpx
import pytest
from fastapi.testclient import TestClient

from app import main as main_module
from app.main import app
from app.schemas import AnalyzeResponse, FindingCandidate, SessionSnapshot
from app.telegram.config import (
    DEFAULT_ADMIN_DASHBOARD_URL,
    TelegramSettings,
    get_telegram_settings,
)
from app.telegram.notifier import (
    format_anomaly_alert_message,
    notify_anomaly_if_needed,
)

BASE_TARGET = SessionSnapshot(
    id="12345678-0000-4000-8000-000000000009",
    tutor_id="tutor-uuid-0001",
    student_id="student-uuid-0002",
    subject_ids=["sub-1", "sub-2"],
    lesson_date="2026-10-10",
    start_time="08:15",
    duration_minutes=90,
    submitted_at="2026-10-10T10:05:00.000Z",
)

SECRET_TOKEN = "999999999:AAH_SECRET_DUMMY_TOKEN_DO_NOT_LOG"


def _configured_settings(**overrides) -> TelegramSettings:
    base = dict(
        enabled=True,
        bot_token=SECRET_TOKEN,
        chat_ids=("-1001122334455",),
        admin_dashboard_url=DEFAULT_ADMIN_DASHBOARD_URL,
        timeout_seconds=8.0,
    )
    base.update(overrides)
    return TelegramSettings(**base)


def test_telegram_settings_parsing_and_dedup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TELEGRAM_NOTIFICATIONS_ENABLED", "true")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", f"  {SECRET_TOKEN}  ")
    monkeypatch.setenv(
        "TELEGRAM_ADMIN_CHAT_ID", " -100111222333 , , 987654321, -100111222333 "
    )
    monkeypatch.setenv("TELEGRAM_TIMEOUT_SECONDS", "99")

    settings = get_telegram_settings()
    assert settings.enabled is True
    assert settings.bot_token == SECRET_TOKEN
    assert settings.chat_ids == ("-100111222333", "987654321")
    assert settings.timeout_seconds == 20.0
    assert settings.is_configured is True

    monkeypatch.setenv("TELEGRAM_NOTIFICATIONS_ENABLED", "false")
    assert get_telegram_settings().is_configured is False

    monkeypatch.setenv("TELEGRAM_NOTIFICATIONS_ENABLED", "true")
    monkeypatch.setenv("TELEGRAM_ADMIN_CHAT_ID", "")
    assert get_telegram_settings().is_configured is False


def test_format_message_rejected_with_html_escape_and_wib() -> None:
    response = AnalyzeResponse(
        validity="rejected",
        validity_reason="Terdeteksi <duplikat> persis & durasi > 180 menit.",
        findings=[
            FindingCandidate(
                lesson_session_id=BASE_TARGET.id,
                related_lesson_session_id="abcdef12-0000-4000-8000-000000000008",
                finding_type="suspected_duplicate",
                severity="high",
                reason="Sesi identik sudah dikirim <sebelumnya>.",
                evidence_summary="Tutor & murid sama di 2026-10-10.",
            )
        ],
    )

    msg = format_anomaly_alert_message(BASE_TARGET, response)
    assert "DITOLAK" in msg
    assert "Ditolak (rejected)" in msg
    assert "<code>12345678</code>" in msg
    assert "08:15 WIB | 90 menit (2 mapel)" in msg
    assert "10 Okt 2026, 17:05 WIB" in msg
    assert "&lt;duplikat&gt; persis &amp; durasi &gt; 180 menit." in msg
    assert "&lt;sebelumnya&gt;" in msg
    assert "<code>abcdef12</code>" in msg
    # Pastikan Zero-PII: tutor_id / student_id mentah tidak ikut bocor
    assert "tutor-uuid-0001" not in msg
    assert "student-uuid-0002" not in msg


def test_format_message_needs_revision_without_start_time_and_truncation() -> None:
    target = BASE_TARGET.model_copy(update={"start_time": None, "duration_minutes": 200})
    many_findings = [
        FindingCandidate(
            lesson_session_id=target.id,
            finding_type="duration_outlier",
            severity="medium",
            reason="Durasi sesi melebihi batas maksimal 180 menit. " + ("x" * 450),
            evidence_summary="Bukti detail " + ("y" * 350),
        )
        for _ in range(6)
    ]
    response = AnalyzeResponse(
        validity="needs_revision",
        validity_reason="Perlu tinjauan admin.",
        findings=many_findings,
    )

    msg = format_anomaly_alert_message(target, response)
    assert "PERLU REVISI" in msg
    assert "- WIB | 200 menit (2 mapel)" in msg
    assert len(msg) <= 3800
    assert "detail temuan lainnya tersedia di Dashboard Admin" in msg


def test_notify_skips_valid_and_unconfigured() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    transport = httpx.MockTransport(handler)
    valid_res = AnalyzeResponse(
        validity="valid",
        validity_reason="Sesi valid.",
        findings=[],
    )
    flagged_res = AnalyzeResponse(
        validity="needs_revision",
        validity_reason="Durasi perlu tinjauan.",
        findings=[],
    )

    # 1. Valid -> 0 HTTP requests
    assert (
        asyncio.run(
            notify_anomaly_if_needed(
                BASE_TARGET,
                valid_res,
                settings=_configured_settings(),
                transport=transport,
            )
        )
        is False
    )
    # 2. Disabled -> 0 HTTP requests
    assert (
        asyncio.run(
            notify_anomaly_if_needed(
                BASE_TARGET,
                flagged_res,
                settings=_configured_settings(enabled=False),
                transport=transport,
            )
        )
        is False
    )
    # 3. Missing chat_ids -> 0 HTTP requests
    assert (
        asyncio.run(
            notify_anomaly_if_needed(
                BASE_TARGET,
                flagged_res,
                settings=_configured_settings(chat_ids=()),
                transport=transport,
            )
        )
        is False
    )
    assert calls == []


def test_notify_delivers_payload_to_multiple_chats() -> None:
    sent_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == f"/bot{SECRET_TOKEN}/sendMessage"
        payload = json.loads(request.content.decode("utf-8"))
        sent_payloads.append(payload)
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 42}})

    response = AnalyzeResponse(
        validity="needs_revision",
        validity_reason="Durasi 181 menit melebihi batas maksimal 180 menit.",
        findings=[
            FindingCandidate(
                lesson_session_id=BASE_TARGET.id,
                finding_type="duration_outlier",
                severity="high",
                reason="Durasi 181 menit melewati batas 180 menit.",
            )
        ],
    )
    settings = _configured_settings(chat_ids=("-1001234567890", "555111222"))

    ok = asyncio.run(
        notify_anomaly_if_needed(
            BASE_TARGET,
            response,
            settings=settings,
            transport=httpx.MockTransport(handler),
        )
    )

    assert ok is True
    assert len(sent_payloads) == 2
    assert [p["chat_id"] for p in sent_payloads] == ["-1001234567890", "555111222"]
    first = sent_payloads[0]
    assert first["parse_mode"] == "HTML"
    assert first["disable_web_page_preview"] is True
    assert first["reply_markup"] == {
        "inline_keyboard": [
            [{"text": "Buka Dashboard Admin", "url": DEFAULT_ADMIN_DASHBOARD_URL}]
        ]
    }


def test_notify_handles_http_500_and_connect_error_without_leaking_token(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    flagged_res = AnalyzeResponse(
        validity="rejected",
        validity_reason="Duplikat persis.",
        findings=[],
    )

    def error_500(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"ok": False, "description": "Server error"})

    def connect_fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    assert (
        asyncio.run(
            notify_anomaly_if_needed(
                BASE_TARGET,
                flagged_res,
                settings=_configured_settings(),
                transport=httpx.MockTransport(error_500),
            )
        )
        is False
    )
    assert (
        asyncio.run(
            notify_anomaly_if_needed(
                BASE_TARGET,
                flagged_res,
                settings=_configured_settings(),
                transport=httpx.MockTransport(connect_fail),
            )
        )
        is False
    )

    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "status=500" in combined_logs
    assert "type=ConnectError" in combined_logs
    assert SECRET_TOKEN not in combined_logs
    assert logging.getLogger("httpx").level >= logging.WARNING


def test_analyze_endpoint_triggers_background_notifier_only_for_anomalies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    triggered: list[tuple[str, str]] = []

    async def fake_notify(target: SessionSnapshot, response: AnalyzeResponse) -> bool:
        triggered.append((target.id, response.validity))
        return True

    monkeypatch.setattr(main_module, "notify_anomaly_if_needed", fake_notify)

    base_session = {
        "id": "00000000-0000-4000-8000-000000000009",
        "tutor_id": "00000000-0000-4000-8002-000000000001",
        "student_id": "00000000-0000-4000-8003-000000000002",
        "subject_ids": ["00000000-0000-4000-8004-000000000001"],
        "lesson_date": "2026-10-10",
        "start_time": "08:15",
        "duration_minutes": 90,
        "submitted_at": "2026-10-10T10:05:00.000Z",
    }

    with TestClient(app) as client:
        # 1. Valid -> tidak memicu notifier
        res_valid = client.post(
            "/v1/anomaly/analyze",
            json={"target": base_session, "comparisons": []},
        )
        assert res_valid.status_code == 200
        assert res_valid.json()["validity"] == "valid"
        assert triggered == []

        # 2. Needs revision (181 menit) -> memicu notifier di background
        res_rev = client.post(
            "/v1/anomaly/analyze",
            json={
                "target": {**base_session, "duration_minutes": 181},
                "comparisons": [],
            },
        )
        assert res_rev.status_code == 200
        assert res_rev.json()["validity"] == "needs_revision"
        assert triggered == [(base_session["id"], "needs_revision")]

        # 3. Rejected (duplikat persis) -> memicu notifier di background
        earlier = {
            **base_session,
            "id": "00000000-0000-4000-8000-000000000008",
            "submitted_at": "2026-10-10T09:00:00.000Z",
        }
        res_rej = client.post(
            "/v1/anomaly/analyze",
            json={"target": base_session, "comparisons": [earlier]},
        )
        assert res_rej.status_code == 200
        assert res_rej.json()["validity"] == "rejected"
        assert triggered == [
            (base_session["id"], "needs_revision"),
            (base_session["id"], "rejected"),
        ]


def test_health_endpoint_reflects_telegram_alerts_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with TestClient(app) as client:
        # Default autouse conftest menonaktifkan Telegram
        res_off = client.get("/health")
        assert res_off.status_code == 200
        assert res_off.json()["telegram_alerts_configured"] is False

        monkeypatch.setenv("TELEGRAM_NOTIFICATIONS_ENABLED", "true")
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", SECRET_TOKEN)
        monkeypatch.setenv("TELEGRAM_ADMIN_CHAT_ID", "-1001234567890")
        res_on = client.get("/health")
        assert res_on.status_code == 200
        assert res_on.json()["telegram_alerts_configured"] is True
