"""Stage 8: Threat persistence, in-app alerts, and optional SMTP / Telegram webhook notifications."""

from __future__ import annotations

import logging
import os
import smtplib
from email.message import EmailMessage
from typing import Any

import requests
from dotenv import load_dotenv

import db

load_dotenv()
logger = logging.getLogger("clara.notifier")


def _get_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, str(default)).strip().lower()
    return raw in ("1", "true", "yes", "on")


def get_alert_threshold() -> int:
    try:
        return max(0, min(100, int(os.getenv("ALERT_RISK_THRESHOLD", "65"))))
    except ValueError:
        return 65


def _severity_for_score(risk_score: int) -> str:
    if risk_score >= 85:
        return "CRITICAL"
    if risk_score >= 65:
        return "HIGH"
    if risk_score >= 35:
        return "MEDIUM"
    return "LOW"


def send_smtp_alert(subject: str, body: str) -> bool:
    """Optionally send alert via SMTP if ENABLE_SMTP_ALERTS=true and credentials are set."""
    if not _get_bool_env("ENABLE_SMTP_ALERTS", False):
        return False
    host = os.getenv("SMTP_HOST", "").strip()
    port_raw = os.getenv("SMTP_PORT", "587").strip()
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASSWORD", "").strip()
    to_addr = os.getenv("ALERT_EMAIL_TO", "").strip()
    if not (host and user and password and to_addr):
        logger.warning("SMTP alert skipped: missing SMTP_* or ALERT_EMAIL_TO settings.")
        return False
    try:
        port = int(port_raw)
        msg = EmailMessage()
        msg["Subject"] = f"[Clara Alert] {subject}"
        msg["From"] = user
        msg["To"] = to_addr
        msg.set_content(body)
        with smtplib.SMTP(host, port, timeout=15) as server:
            server.starttls()
            server.login(user, password)
            server.send_message(msg)
        return True
    except Exception as exc:
        logger.warning("SMTP alert delivery failed: %s", exc)
        return False


def send_telegram_alert(text: str) -> bool:
    """Optionally send alert via Telegram Bot API if ENABLE_TELEGRAM_ALERTS=true."""
    if not _get_bool_env("ENABLE_TELEGRAM_ALERTS", False):
        return False
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not (token and chat_id):
        logger.warning("Telegram alert skipped: missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID.")
        return False
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": text[:3900]},
            timeout=10,
        )
        return resp.ok
    except Exception as exc:
        logger.warning("Telegram alert delivery failed: %s", exc)
        return False


def record_and_notify(
    report: dict[str, Any],
    *,
    account: str = "manual",
    mailbox: str = "manual",
    uid: str = "",
    source: str = "manual",
    send_external: bool = True,
) -> dict[str, Any]:
    """Save scan result to SQLite and raise in-app + optional external alerts when risk_score >= threshold."""
    filter_info = report.get("filter_info", {})
    scan_id = db.save_scan_result(
        report,
        account=account,
        mailbox=mailbox,
        uid=uid,
        source=source,
        is_bank_email=bool(filter_info.get("is_bank_email", True)),
        matched_keywords=list(filter_info.get("matched_keywords", [])),
    )

    risk_score = int(report.get("risk_score", 0))
    verdict = str(report.get("verdict", "SAFE")).upper()
    threshold = get_alert_threshold()
    meta = report.get("email_meta", {})
    sender = meta.get("sender_email", "") or meta.get("sender_raw", "unknown")
    subject = meta.get("subject", "(No subject)")
    alert_id: int | None = None
    channels: list[str] = []

    if risk_score >= threshold or verdict == "SUSPICIOUS":
        severity = _severity_for_score(risk_score)
        top_reasons = report.get("plain_english_reasons", [])[:3]
        reasons_txt = "\n".join(f"- {r}" for r in top_reasons)
        title = f"{verdict} ({risk_score}/100): {subject[:90]}"
        message = (
            f"Sender: {sender}\n"
            f"Risk Score: {risk_score}/100 ({verdict})\n"
            f"Top Reasons:\n{reasons_txt}\n"
            f"Action: {report.get('recommended_action', '')}"
        )
        channels.append("in_app")
        if send_external and risk_score >= threshold:
            if send_smtp_alert(title, message):
                channels.append("smtp")
            if send_telegram_alert(f"Clara {severity} Alert\n{title}\n\n{message}"):
                channels.append("telegram")

        alert_id = db.create_alert(
            scan_id=scan_id,
            severity=severity,
            title=title,
            message=message,
            risk_score=risk_score,
            verdict=verdict,
            sender=sender,
            subject=subject,
            channels_sent=",".join(channels),
        )

    return {
        "scan_id": scan_id,
        "alert_id": alert_id,
        "risk_score": risk_score,
        "verdict": verdict,
        "channels_sent": channels,
    }
