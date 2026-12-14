"""
Formatter & Pengirim Push Notifikasi Telegram untuk Anomali Validitas Absensi.

Berjalan secara non-blocking melalui FastAPI BackgroundTasks khusus saat hasil
validasi absensi berstatus `needs_revision` atau `rejected`. Seluruh pesan bebas
data identitas pribadi (Zero-PII) dan aman terhadap HTML Telegram.
"""

import html
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from ..schemas import AnalyzeResponse, SessionSnapshot
from .config import TELEGRAM_API_BASE_URL, TelegramSettings, get_telegram_settings

logger = logging.getLogger(__name__)
# Cegah httpx mencetak URL sendMessage (yang memuat token bot) ke log pada level INFO.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

_WIB_TZ = timezone(timedelta(hours=7))
_INDONESIAN_MONTHS = (
    "",
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "Mei",
    "Jun",
    "Jul",
    "Agu",
    "Sep",
    "Okt",
    "Nov",
    "Des",
)
_FINDING_TYPE_LABELS: dict[str, str] = {
    "suspected_duplicate": "Duplikat Sesi",
    "duration_outlier": "Durasi Tidak Wajar",
    "late_start": "Jam Mulai di Luar Operasional",
    "unusual_pattern": "Jadwal Bentrok",
}
_ALERT_VALIDITIES = {"needs_revision", "rejected"}
_MAX_TELEGRAM_TEXT_LENGTH = 3800


def _format_wib_timestamp(raw_iso: str) -> str:
    """Mengubah timestamp ISO-8601 UTC menjadi format ringkas WIB (UTC+7)."""
    cleaned = (raw_iso or "").strip()
    if not cleaned:
        return "-"
    normalized = f"{cleaned[:-1]}+00:00" if cleaned.upper().endswith("Z") else cleaned
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return cleaned
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt_wib = dt.astimezone(_WIB_TZ)
    month_name = _INDONESIAN_MONTHS[dt_wib.month]
    return f"{dt_wib.day} {month_name} {dt_wib.year}, {dt_wib.hour:02d}:{dt_wib.minute:02d} WIB"


def _clip_plain_text(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    return value[: max_chars - 3].rstrip() + "..."


def format_anomaly_alert_message(
    target: SessionSnapshot, response: AnalyzeResponse
) -> str:
    """Menyusun pesan HTML Telegram Zero-PII dari metadata sesi & hasil validasi AI."""
    if response.validity == "rejected":
        header = "🚨 <b>ANOMALI ABSENSI — DITOLAK</b>"
        status_label = "Ditolak (rejected)"
    else:
        header = "⚠️ <b>ANOMALI ABSENSI — PERLU REVISI</b>"
        status_label = "Perlu Revisi (needs_revision)"

    session_short = html.escape(target.id[:8] if target.id else "-")
    lesson_date = html.escape(target.lesson_date or "-")
    start_display = html.escape(target.start_time) if target.start_time else "-"
    submitted_wib = html.escape(_format_wib_timestamp(target.submitted_at))
    reason_summary = html.escape(_clip_plain_text(response.validity_reason, 700))

    lines = [
        header,
        "",
        f"• <b>Status AI:</b> {html.escape(status_label)}",
        f"• <b>ID Sesi:</b> <code>{session_short}</code>",
        f"• <b>Tanggal:</b> {lesson_date}",
        (
            f"• <b>Jam &amp; Durasi:</b> {start_display} WIB | "
            f"{target.duration_minutes} menit ({len(target.subject_ids)} mapel)"
        ),
        f"• <b>Dikirim:</b> {submitted_wib}",
        "",
        "<b>Ringkasan:</b>",
        reason_summary,
    ]

    if response.findings:
        lines.extend(["", f"<b>Temuan ({len(response.findings)}):</b>"])
        current_len = sum(len(line) + 1 for line in lines)
        reserve_footer = 90

        for idx, finding in enumerate(response.findings, start=1):
            label = _FINDING_TYPE_LABELS.get(finding.finding_type, finding.finding_type)
            severity = finding.severity.upper()
            plain_reason = _clip_plain_text(finding.reason, 500)
            item = (
                f"{idx}. <b>[{html.escape(severity)}] {html.escape(label)}</b> — "
                f"{html.escape(plain_reason)}"
            )
            if finding.evidence_summary:
                plain_evidence = _clip_plain_text(finding.evidence_summary, 400)
                item += f"\n   <i>Bukti:</i> {html.escape(plain_evidence)}"
            if finding.related_lesson_session_id:
                ref_short = html.escape(finding.related_lesson_session_id[:8])
                item += f" <i>(Ref sesi: <code>{ref_short}</code>)</i>"

            if current_len + len(item) + 1 + reserve_footer > _MAX_TELEGRAM_TEXT_LENGTH:
                lines.append("<i>... (detail temuan lainnya tersedia di Dashboard Admin)</i>")
                break
            lines.append(item)
            current_len += len(item) + 1

    return "\n".join(lines)


def build_admin_dashboard_markup(admin_dashboard_url: str) -> dict[str, Any] | None:
    """Membangun tombol inline keyboard menuju Dashboard Admin jika URL valid."""
    cleaned = (admin_dashboard_url or "").strip()
    if cleaned.startswith(("http://", "https://")):
        return {
            "inline_keyboard": [[{"text": "Buka Dashboard Admin", "url": cleaned}]]
        }
    return None


async def send_telegram_message(
    chat_id: str,
    text: str,
    settings: TelegramSettings,
    reply_markup: dict[str, Any] | None = None,
    client: httpx.AsyncClient | None = None,
) -> bool:
    """
    Mengirim satu pesan ke Telegram Bot API `sendMessage`.
    Menangkap seluruh error jaringan/HTTP tanpa pernah mencatat token bot ke log.
    """
    endpoint = f"{TELEGRAM_API_BASE_URL}/bot{settings.bot_token}/sendMessage"
    payload: dict[str, Any] = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup

    async def _post(active_client: httpx.AsyncClient) -> bool:
        response = await active_client.post(endpoint, json=payload)
        if response.status_code != 200:
            logger.warning(
                "Gagal mengirim alert Telegram ke chat_id=%s (status=%s)",
                chat_id,
                response.status_code,
            )
            return False
        data = response.json()
        if not isinstance(data, dict) or data.get("ok") is not True:
            logger.warning(
                "Respons Telegram tidak valid untuk chat_id=%s (ok=%s)",
                chat_id,
                data.get("ok") if isinstance(data, dict) else None,
            )
            return False
        return True

    try:
        if client is not None:
            return await _post(client)
        async with httpx.AsyncClient(timeout=settings.timeout_seconds) as local_client:
            return await _post(local_client)
    except Exception as exc:
        # Catat hanya chat_id & nama tipe exception agar token bot di URL tidak bocor ke log.
        logger.warning(
            "Error koneksi saat mengirim alert Telegram ke chat_id=%s (type=%s)",
            chat_id,
            type(exc).__name__,
        )
        return False


async def notify_anomaly_if_needed(
    target: SessionSnapshot,
    response: AnalyzeResponse,
    settings: TelegramSettings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> bool:
    """
    Mengirim push alert ke seluruh target chat Telegram bila status absensi
    adalah `needs_revision` atau `rejected` dan konfigurasi Telegram aktif.
    """
    if response.validity not in _ALERT_VALIDITIES:
        return False

    cfg = settings or get_telegram_settings()
    if not cfg.is_configured:
        return False

    message_text = format_anomaly_alert_message(target=target, response=response)
    reply_markup = build_admin_dashboard_markup(cfg.admin_dashboard_url)

    delivered_any = False
    async with httpx.AsyncClient(
        timeout=cfg.timeout_seconds, transport=transport
    ) as client:
        for chat_id in cfg.chat_ids:
            ok = await send_telegram_message(
                chat_id=chat_id,
                text=message_text,
                settings=cfg,
                reply_markup=reply_markup,
                client=client,
            )
            delivered_any = delivered_any or ok

    return delivered_any
