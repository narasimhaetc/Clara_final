"""Stage 3: Background IMAP polling loop storing processed UIDs in SQLite clara.db."""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv

import db
from bank_filter import filter_and_preprocess
from email_connector import ReadOnlyIMAPConnector, get_imap_config
from notifier import record_and_notify
from xai_engine import get_xai_engine

load_dotenv()
logger = logging.getLogger("clara.monitor")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_poll_interval() -> int:
    try:
        return max(10, int(os.getenv("POLL_INTERVAL_SECONDS", "60")))
    except ValueError:
        return 60


def poll_once() -> dict[str, Any]:
    """Perform a single read-only IMAP poll cycle; skips UIDs already stored in clara.db."""
    cfg = get_imap_config()
    if not cfg["configured"]:
        msg = "IMAP not configured (.env missing IMAP_USER / IMAP_PASSWORD)."
        db.update_monitor_state(last_poll_at=_utc_now(), last_status="Unconfigured", last_error=msg)
        return {"ok": False, "error": msg, "checked": 0, "bank": 0, "threats": 0}

    checked = 0
    bank_matched = 0
    threats = 0
    engine = get_xai_engine()

    try:
        with ReadOnlyIMAPConnector(cfg) as conn:
            uids = conn.list_recent_uids(limit=cfg["fetch_limit"])
            for uid in uids:
                if db.is_uid_processed(cfg["user"], cfg["folder"], uid):
                    continue
                email_msg = conn.fetch_message_peek(uid)
                if email_msg is None:
                    continue
                checked += 1
                filtered = filter_and_preprocess(
                    email_msg.subject, email_msg.body_text, email_msg.body_html
                )
                db.mark_uid_processed(
                    cfg["user"],
                    cfg["folder"],
                    uid,
                    message_id=email_msg.message_id,
                    is_bank_email=filtered.is_bank_email,
                )
                if not filtered.is_bank_email:
                    continue

                bank_matched += 1
                report = engine.analyze_message(email_msg)
                result = record_and_notify(
                    report,
                    account=cfg["user"],
                    mailbox=cfg["folder"],
                    uid=uid,
                    source="imap",
                    send_external=True,
                )
                if result["risk_score"] >= 65:
                    threats += 1

        status_text = f"OK — {checked} new, {bank_matched} bank, {threats} threats"
        db.update_monitor_state(
            last_poll_at=_utc_now(),
            last_status=status_text,
            last_error="",
            inc_checked=checked,
            inc_bank=bank_matched,
            inc_threats=threats,
        )
        return {"ok": True, "checked": checked, "bank": bank_matched, "threats": threats, "error": ""}
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        logger.warning("Monitor poll error: %s", err)
        db.update_monitor_state(
            last_poll_at=_utc_now(),
            last_status="Error",
            last_error=err,
        )
        return {"ok": False, "error": err, "checked": checked, "bank": bank_matched, "threats": threats}


class BackgroundMonitor:
    """Thread-safe daemon monitor controllable from Streamlit or CLI."""

    def __init__(self, interval_seconds: int | None = None) -> None:
        self.interval_seconds = interval_seconds or get_poll_interval()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        with self._lock:
            return bool(self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set())

    def start(self) -> bool:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._stop_event.clear()
            db.update_monitor_state(is_running=True, last_status="Starting...", last_error="")
            self._thread = threading.Thread(target=self._run_loop, name="clara-imap-monitor", daemon=True)
            self._thread.start()
            return True

    def stop(self) -> None:
        with self._lock:
            self._stop_event.set()
            db.update_monitor_state(is_running=False, last_status="Paused")

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            poll_once()
            self._stop_event.wait(timeout=self.interval_seconds)
        db.update_monitor_state(is_running=False, last_status="Stopped")


_GLOBAL_MONITOR: BackgroundMonitor | None = None


def get_background_monitor() -> BackgroundMonitor:
    global _GLOBAL_MONITOR
    if _GLOBAL_MONITOR is None:
        _GLOBAL_MONITOR = BackgroundMonitor()
    return _GLOBAL_MONITOR


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    db.init_db()
    interval = get_poll_interval()
    logger.info("Starting Clara IMAP monitor (interval=%ds). Press Ctrl+C to stop.", interval)
    db.update_monitor_state(is_running=True, last_status="Running (CLI)", last_error="")
    try:
        while True:
            res = poll_once()
            logger.info("Poll result: %s", res)
            time.sleep(interval)
    except KeyboardInterrupt:
        logger.info("Stopping Clara monitor...")
        db.update_monitor_state(is_running=False, last_status="Stopped")


if __name__ == "__main__":
    main()
