"""SQLite persistence layer for Clara (processed UIDs, scan results, alerts, monitor state)."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
_DB_LOCK = threading.Lock()


def get_db_path() -> Path:
    raw = os.getenv("CLARA_DB_PATH", "clara.db").strip() or "clara.db"
    p = Path(raw)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=20.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db(db_path: Path | None = None) -> None:
    """Create Clara SQLite tables if they do not exist."""
    with _DB_LOCK:
        with _connect(db_path) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS processed_emails (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account TEXT NOT NULL,
                    mailbox TEXT NOT NULL,
                    uid TEXT NOT NULL,
                    message_id TEXT,
                    is_bank_email INTEGER NOT NULL DEFAULT 0,
                    processed_at TEXT NOT NULL,
                    UNIQUE(account, mailbox, uid)
                );

                CREATE TABLE IF NOT EXISTS scan_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account TEXT NOT NULL DEFAULT 'manual',
                    mailbox TEXT NOT NULL DEFAULT 'manual',
                    uid TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'manual',
                    sender TEXT NOT NULL DEFAULT '',
                    sender_display TEXT NOT NULL DEFAULT '',
                    subject TEXT NOT NULL DEFAULT '',
                    masked_preview TEXT NOT NULL DEFAULT '',
                    date_header TEXT NOT NULL DEFAULT '',
                    is_bank_email INTEGER NOT NULL DEFAULT 1,
                    matched_keywords TEXT NOT NULL DEFAULT '[]',
                    spf_status TEXT NOT NULL DEFAULT 'unknown',
                    dkim_status TEXT NOT NULL DEFAULT 'unknown',
                    dmarc_status TEXT NOT NULL DEFAULT 'unknown',
                    risk_score INTEGER NOT NULL DEFAULT 0,
                    verdict TEXT NOT NULL DEFAULT 'SAFE',
                    classical_prob REAL NOT NULL DEFAULT 0.0,
                    quantum_prob REAL NOT NULL DEFAULT 0.0,
                    models_agree INTEGER NOT NULL DEFAULT 1,
                    report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scan_id INTEGER NOT NULL,
                    severity TEXT NOT NULL,
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    risk_score INTEGER NOT NULL,
                    verdict TEXT NOT NULL,
                    sender TEXT NOT NULL DEFAULT '',
                    subject TEXT NOT NULL DEFAULT '',
                    channels_sent TEXT NOT NULL DEFAULT 'in_app',
                    acknowledged INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(scan_id) REFERENCES scan_results(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS monitor_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    is_running INTEGER NOT NULL DEFAULT 0,
                    last_poll_at TEXT,
                    last_status TEXT NOT NULL DEFAULT 'Idle',
                    last_error TEXT NOT NULL DEFAULT '',
                    emails_checked_total INTEGER NOT NULL DEFAULT 0,
                    bank_emails_total INTEGER NOT NULL DEFAULT 0,
                    threats_blocked_total INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_scan_results_created
                    ON scan_results(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_scan_results_verdict
                    ON scan_results(verdict);
                CREATE INDEX IF NOT EXISTS idx_alerts_created
                    ON alerts(created_at DESC);
                """
            )
            now = _utc_now_iso()
            conn.execute(
                """
                INSERT OR IGNORE INTO monitor_state
                    (id, is_running, last_poll_at, last_status, last_error,
                     emails_checked_total, bank_emails_total, threats_blocked_total, updated_at)
                VALUES (1, 0, NULL, 'Idle', '', 0, 0, 0, ?)
                """,
                (now,),
            )
            conn.commit()


def is_uid_processed(account: str, mailbox: str, uid: str, db_path: Path | None = None) -> bool:
    init_db(db_path)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            row = conn.execute(
                "SELECT 1 FROM processed_emails WHERE account = ? AND mailbox = ? AND uid = ? LIMIT 1",
                (account, mailbox, str(uid)),
            ).fetchone()
            return row is not None


def mark_uid_processed(
    account: str,
    mailbox: str,
    uid: str,
    message_id: str = "",
    is_bank_email: bool = False,
    db_path: Path | None = None,
) -> bool:
    """Record a message UID. Returns True if newly inserted, False if duplicate."""
    init_db(db_path)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO processed_emails
                    (account, mailbox, uid, message_id, is_bank_email, processed_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (account, mailbox, str(uid), message_id, int(is_bank_email), _utc_now_iso()),
            )
            conn.commit()
            return cur.rowcount > 0


def save_scan_result(
    report: dict[str, Any],
    *,
    account: str = "manual",
    mailbox: str = "manual",
    uid: str = "",
    source: str = "manual",
    is_bank_email: bool = True,
    matched_keywords: list[str] | None = None,
    db_path: Path | None = None,
) -> int:
    """Persist a full XAI scan result and return its row id."""
    init_db(db_path)
    headers = report.get("auth_status", {})
    meta = report.get("email_meta", {})
    now = _utc_now_iso()
    with _DB_LOCK:
        with _connect(db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO scan_results (
                    account, mailbox, uid, source, sender, sender_display, subject,
                    masked_preview, date_header, is_bank_email, matched_keywords,
                    spf_status, dkim_status, dmarc_status, risk_score, verdict,
                    classical_prob, quantum_prob, models_agree, report_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    account,
                    mailbox,
                    str(uid),
                    source,
                    meta.get("sender_email", "") or meta.get("sender_raw", ""),
                    meta.get("sender_display", ""),
                    meta.get("subject", ""),
                    report.get("masked_preview", "")[:500],
                    meta.get("date_header", ""),
                    int(is_bank_email),
                    json.dumps(matched_keywords or []),
                    headers.get("spf", "unknown"),
                    headers.get("dkim", "unknown"),
                    headers.get("dmarc", "unknown"),
                    int(report.get("risk_score", 0)),
                    str(report.get("verdict", "SAFE")),
                    float(report.get("classical", {}).get("probability", 0.0)),
                    float(report.get("quantum", {}).get("probability", 0.0)),
                    int(bool(report.get("models_agree", True))),
                    json.dumps(report),
                    now,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)


def _deserialize_scan_row(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    try:
        item["matched_keywords"] = json.loads(item.get("matched_keywords") or "[]")
    except json.JSONDecodeError:
        item["matched_keywords"] = []
    try:
        item["report"] = json.loads(item.get("report_json") or "{}")
    except json.JSONDecodeError:
        item["report"] = {}
    item["models_agree"] = bool(item.get("models_agree"))
    item["is_bank_email"] = bool(item.get("is_bank_email"))
    return item


def get_scan_results(
    limit: int = 100,
    verdict: str | None = None,
    source: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []
    if verdict and verdict.upper() != "ALL":
        clauses.append("verdict = ?")
        params.append(verdict.upper())
    if source and source.lower() != "all":
        clauses.append("source = ?")
        params.append(source.lower())
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(int(limit))
    with _DB_LOCK:
        with _connect(db_path) as conn:
            rows = conn.execute(
                f"SELECT * FROM scan_results {where} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
    return [_deserialize_scan_row(r) for r in rows]


def get_scan_by_id(scan_id: int, db_path: Path | None = None) -> dict[str, Any] | None:
    init_db(db_path)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            row = conn.execute(
                "SELECT * FROM scan_results WHERE id = ?",
                (int(scan_id),),
            ).fetchone()
    return _deserialize_scan_row(row) if row else None


def create_alert(
    scan_id: int,
    severity: str,
    title: str,
    message: str,
    risk_score: int,
    verdict: str,
    sender: str = "",
    subject: str = "",
    channels_sent: str = "in_app",
    db_path: Path | None = None,
) -> int:
    init_db(db_path)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO alerts (
                    scan_id, severity, title, message, risk_score,
                    verdict, sender, subject, channels_sent, acknowledged, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    int(scan_id),
                    severity.upper(),
                    title,
                    message,
                    int(risk_score),
                    verdict.upper(),
                    sender,
                    subject,
                    channels_sent,
                    _utc_now_iso(),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)


def get_alerts(
    limit: int = 100,
    severity: str | None = None,
    only_unacknowledged: bool = False,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []
    if severity and severity.upper() != "ALL":
        clauses.append("severity = ?")
        params.append(severity.upper())
    if only_unacknowledged:
        clauses.append("acknowledged = 0")
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(int(limit))
    with _DB_LOCK:
        with _connect(db_path) as conn:
            rows = conn.execute(
                f"SELECT * FROM alerts {where} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
    return [dict(r) for r in rows]


def acknowledge_alert(alert_id: int, db_path: Path | None = None) -> None:
    init_db(db_path)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            conn.execute(
                "UPDATE alerts SET acknowledged = 1 WHERE id = ?",
                (int(alert_id),),
            )
            conn.commit()


def get_monitor_state(db_path: Path | None = None) -> dict[str, Any]:
    init_db(db_path)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            row = conn.execute("SELECT * FROM monitor_state WHERE id = 1").fetchone()
    return dict(row) if row else {}


def update_monitor_state(
    *,
    is_running: bool | None = None,
    last_poll_at: str | None = None,
    last_status: str | None = None,
    last_error: str | None = None,
    inc_checked: int = 0,
    inc_bank: int = 0,
    inc_threats: int = 0,
    db_path: Path | None = None,
) -> None:
    init_db(db_path)
    updates: list[str] = ["updated_at = ?"]
    params: list[Any] = [_utc_now_iso()]
    if is_running is not None:
        updates.append("is_running = ?")
        params.append(int(is_running))
    if last_poll_at is not None:
        updates.append("last_poll_at = ?")
        params.append(last_poll_at)
    if last_status is not None:
        updates.append("last_status = ?")
        params.append(last_status)
    if last_error is not None:
        updates.append("last_error = ?")
        params.append(last_error)
    if inc_checked:
        updates.append("emails_checked_total = emails_checked_total + ?")
        params.append(int(inc_checked))
    if inc_bank:
        updates.append("bank_emails_total = bank_emails_total + ?")
        params.append(int(inc_bank))
    if inc_threats:
        updates.append("threats_blocked_total = threats_blocked_total + ?")
        params.append(int(inc_threats))
    with _DB_LOCK:
        with _connect(db_path) as conn:
            conn.execute(
                f"UPDATE monitor_state SET {', '.join(updates)} WHERE id = 1",
                params,
            )
            conn.commit()


def get_stats(db_path: Path | None = None) -> dict[str, int]:
    init_db(db_path)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            total_scanned = conn.execute("SELECT COUNT(*) FROM scan_results").fetchone()[0]
            bank_count = conn.execute(
                "SELECT COUNT(*) FROM scan_results WHERE is_bank_email = 1"
            ).fetchone()[0]
            fake_count = conn.execute(
                "SELECT COUNT(*) FROM scan_results WHERE verdict = 'FAKE'"
            ).fetchone()[0]
            suspicious_count = conn.execute(
                "SELECT COUNT(*) FROM scan_results WHERE verdict = 'SUSPICIOUS'"
            ).fetchone()[0]
            safe_count = conn.execute(
                "SELECT COUNT(*) FROM scan_results WHERE verdict = 'SAFE'"
            ).fetchone()[0]
            unacked_alerts = conn.execute(
                "SELECT COUNT(*) FROM alerts WHERE acknowledged = 0"
            ).fetchone()[0]
            processed_uids = conn.execute("SELECT COUNT(*) FROM processed_emails").fetchone()[0]
    return {
        "total_scanned": int(total_scanned),
        "bank_emails": int(bank_count),
        "threats_blocked": int(fake_count),
        "suspicious_count": int(suspicious_count),
        "safe_count": int(safe_count),
        "active_alerts": int(unacked_alerts),
        "processed_uids": int(processed_uids),
    }
