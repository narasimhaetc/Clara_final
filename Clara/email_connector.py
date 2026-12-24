"""Stage 2: Secure read-only SSL/TLS IMAP email integration using BODY.PEEK[]."""

from __future__ import annotations

import email
import imaplib
import os
import re
import socket
import ssl
from dataclasses import dataclass, field
from email import policy
from email.header import decode_header
from email.utils import parseaddr
from typing import Any

from dotenv import load_dotenv

load_dotenv()

IMAP_PROVIDERS: dict[str, dict[str, Any]] = {
    "Gmail": {"host": "imap.gmail.com", "port": 993},
    "Outlook / Hotmail": {"host": "outlook.office365.com", "port": 993},
    "Yahoo": {"host": "imap.mail.yahoo.com", "port": 993},
    "Custom IMAP": {"host": "", "port": 993},
}

DEFAULT_SCAN_FOLDERS: list[str] = ["INBOX", "[Gmail]/Spam"]
SPAM_FOLDER_FALLBACKS: list[str] = [
    "[Gmail]/Spam",
    "Spam",
    "Junk",
    "Bulk Mail",
    "Junk Email",
    "INBOX.Spam",
    "INBOX.Junk",
]

_IMAP_LIST_RE = re.compile(
    r'^\((?P<flags>[^)]*)\)\s+(?:"(?P<delim>[^"]*)"|NIL)\s+(?P<name>.+)$',
    re.IGNORECASE,
)


def normalize_folder_label(raw_folder: str) -> str:
    """Normalize server mailbox names into clean UI labels ('INBOX', 'SPAM', etc.)."""
    low = (raw_folder or "").strip().strip('"').lower()
    if not low or low == "inbox":
        return "INBOX"
    if any(tok in low for tok in ("spam", "junk", "bulk")):
        return "SPAM"
    return raw_folder.strip().strip('"').upper()


def _parse_imap_list_line(line: bytes | str) -> tuple[str, str] | None:
    text = line.decode("utf-8", errors="replace") if isinstance(line, (bytes, bytearray)) else str(line)
    m = _IMAP_LIST_RE.match(text.strip())
    if not m:
        return None
    flags = m.group("flags").lower()
    name = m.group("name").strip()
    if name.startswith('"') and name.endswith('"') and len(name) >= 2:
        name = name[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return flags, name


def _quote_imap_mailbox(name: str) -> str:
    clean = (name or "").strip()
    if clean.startswith('"') and clean.endswith('"'):
        return clean
    if any(ch in clean for ch in (" ", "(", ")", "{", "%", "*")):
        escaped = clean.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return clean


class IMAPConnectionError(RuntimeError):
    """User-friendly IMAP connection/authentication error (never contains secrets)."""

_RFC822_HEADER_START_RE = re.compile(
    r"^(?:From|To|Subject|Date|Reply-To|Return-Path|Received|Authentication-Results|DKIM-Signature|MIME-Version)\s*:",
    re.IGNORECASE,
)


_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@dataclass
class EmailMessageData:
    uid: str = ""
    mailbox: str = "manual"
    folder: str = "MANUAL"
    account: str = "manual"
    source: str = "manual"
    message_id: str = ""
    sender_raw: str = ""
    sender_display: str = ""
    sender_email: str = ""
    reply_to_raw: str = ""
    return_path_raw: str = ""
    receiver: str = ""
    subject: str = ""
    date_header: str = ""
    body_text: str = ""
    body_html: str = ""
    headers: dict[str, list[str]] = field(default_factory=dict)
    attachments: list[dict[str, Any]] = field(default_factory=list)
    has_headers: bool = False

    def meta_dict(self) -> dict[str, Any]:
        return {
            "uid": self.uid,
            "mailbox": self.mailbox,
            "folder": self.folder,
            "account": self.account,
            "source": self.source,
            "message_id": self.message_id,
            "sender_raw": self.sender_raw,
            "sender_display": self.sender_display,
            "sender_email": self.sender_email,
            "reply_to_raw": self.reply_to_raw,
            "return_path_raw": self.return_path_raw,
            "receiver": self.receiver,
            "subject": self.subject,
            "date_header": self.date_header,
            "has_headers": self.has_headers,
            "attachment_count": len(self.attachments),
        }


def _decode_mime_header(value: str | None) -> str:
    if not value:
        return ""
    try:
        parts = decode_header(str(value))
        decoded: list[str] = []
        for part, charset in parts:
            if isinstance(part, bytes):
                decoded.append(part.decode(charset or "utf-8", errors="replace"))
            else:
                decoded.append(str(part))
        return "".join(decoded).strip()
    except Exception:
        return str(value).strip()


def parse_eml_bytes(
    raw_bytes: bytes,
    *,
    uid: str = "",
    mailbox: str = "upload",
    folder: str | None = None,
    account: str = "upload",
    source: str = "manual",
) -> EmailMessageData:
    """Parse raw RFC-822 / .eml bytes safely without writing attachments to disk."""
    msg = email.message_from_bytes(raw_bytes, policy=policy.default)

    headers: dict[str, list[str]] = {}
    for key, val in msg.items():
        lk = key.lower()
        headers.setdefault(lk, []).append(str(val))

    sender_raw = _decode_mime_header(msg.get("From", ""))
    sender_display, sender_email = parseaddr(sender_raw)
    reply_to_raw = _decode_mime_header(msg.get("Reply-To", ""))
    return_path_raw = _decode_mime_header(msg.get("Return-Path", ""))
    receiver = _decode_mime_header(msg.get("To", ""))
    subject = _decode_mime_header(msg.get("Subject", ""))
    date_header = _decode_mime_header(msg.get("Date", ""))
    message_id = _decode_mime_header(msg.get("Message-ID", ""))

    body_text_parts: list[str] = []
    body_html_parts: list[str] = []
    attachments: list[dict[str, Any]] = []

    if msg.is_multipart():
        for part in msg.walk():
            content_type = (part.get_content_type() or "").lower()
            disposition = str(part.get_content_disposition() or "").lower()
            filename = part.get_filename()

            if filename or disposition == "attachment":
                payload = part.get_payload(decode=True) or b""
                attachments.append(
                    {
                        "filename": _decode_mime_header(filename or "unnamed_attachment"),
                        "content_type": content_type,
                        "size": len(payload),
                    }
                )
                continue

            if content_type == "text/plain":
                try:
                    body_text_parts.append(part.get_content())
                except Exception:
                    raw_p = part.get_payload(decode=True) or b""
                    body_text_parts.append(raw_p.decode(part.get_content_charset() or "utf-8", errors="replace"))
            elif content_type == "text/html":
                try:
                    body_html_parts.append(part.get_content())
                except Exception:
                    raw_p = part.get_payload(decode=True) or b""
                    body_html_parts.append(raw_p.decode(part.get_content_charset() or "utf-8", errors="replace"))
    else:
        content_type = (msg.get_content_type() or "text/plain").lower()
        try:
            content = msg.get_content()
            if isinstance(content, bytes):
                content = content.decode(msg.get_content_charset() or "utf-8", errors="replace")
        except Exception:
            raw_p = msg.get_payload(decode=True) or b""
            content = raw_p.decode(msg.get_content_charset() or "utf-8", errors="replace")

        if content_type == "text/html":
            body_html_parts.append(str(content))
        else:
            body_text_parts.append(str(content))

    has_headers = any(
        k in headers for k in ("from", "authentication-results", "received-spf", "dkim-signature", "return-path")
    )

    resolved_folder = folder if folder else (normalize_folder_label(mailbox) if source == "imap" else source.upper())
    return EmailMessageData(
        uid=str(uid),
        mailbox=mailbox,
        folder=resolved_folder,
        account=account,
        source=source,
        message_id=message_id,
        sender_raw=sender_raw,
        sender_display=sender_display.strip(),
        sender_email=sender_email.strip().lower(),
        reply_to_raw=reply_to_raw,
        return_path_raw=return_path_raw,
        receiver=receiver,
        subject=subject,
        date_header=date_header,
        body_text="\n".join(p for p in body_text_parts if p).strip(),
        body_html="\n".join(p for p in body_html_parts if p).strip(),
        headers=headers,
        attachments=attachments,
        has_headers=has_headers,
    )


def parse_raw_text(
    raw_text: str,
    *,
    subject: str = "",
    sender: str = "",
    source: str = "manual",
) -> EmailMessageData:
    """Parse pasted raw email text, handling missing headers gracefully."""
    text = (raw_text or "").strip()
    lines = text.splitlines()
    # If pasted content resembles a full raw RFC-822 message, parse headers cleanly
    header_like_lines = sum(1 for ln in lines[:10] if _RFC822_HEADER_START_RE.match(ln.strip()))
    if header_like_lines >= 2:
        parsed = parse_eml_bytes(
            text.encode("utf-8", errors="replace"),
            mailbox="paste",
            account="manual",
            source=source,
        )
        if subject and not parsed.subject:
            parsed.subject = subject.strip()
        if sender and not parsed.sender_raw:
            parsed.sender_raw = sender.strip()
            disp, addr = parseaddr(parsed.sender_raw)
            parsed.sender_display = disp.strip()
            parsed.sender_email = addr.strip().lower()
        return parsed

    sender_clean = sender.strip()
    disp, addr = parseaddr(sender_clean) if sender_clean else ("", "")
    return EmailMessageData(
        uid="",
        mailbox="paste",
        account="manual",
        source=source,
        sender_raw=sender_clean,
        sender_display=disp.strip(),
        sender_email=addr.strip().lower(),
        subject=subject.strip(),
        body_text=text,
        has_headers=False,
    )


def get_imap_config() -> dict[str, Any]:
    """Load IMAP settings strictly from environment variables (.env)."""
    load_dotenv(override=False)
    host = os.getenv("IMAP_HOST", "imap.gmail.com").strip()
    port_raw = os.getenv("IMAP_PORT", "993").strip()
    user = os.getenv("IMAP_USER", "").strip()
    password = os.getenv("IMAP_PASSWORD", "").strip()
    folder = os.getenv("IMAP_FOLDER", "INBOX").strip() or "INBOX"
    limit_raw = os.getenv("IMAP_FETCH_LIMIT", "25").strip()

    try:
        port = int(port_raw)
    except ValueError:
        port = 993
    try:
        fetch_limit = max(1, min(200, int(limit_raw)))
    except ValueError:
        fetch_limit = 25

    configured = bool(host and user and password)
    return {
        "host": host,
        "port": port,
        "user": user,
        "password": password,
        "folder": folder,
        "fetch_limit": fetch_limit,
        "configured": configured,
    }


def is_imap_configured() -> bool:
    return bool(get_imap_config()["configured"])


def build_imap_config(
    email_address: str,
    app_password: str,
    *,
    host: str,
    port: int = 993,
    folder: str = "INBOX",
    folders: list[str] | None = None,
    fetch_limit: int = 20,
    provider: str = "Gmail",
) -> dict[str, Any]:
    """Build an in-memory IMAP config dictionary without writing credentials to disk."""
    user = (email_address or "").strip()
    raw_pw = app_password or ""
    had_spaces = any(ch.isspace() for ch in raw_pw.strip())
    host_clean = (host or "").strip()

    # Gmail/Yahoo App Passwords are often copied with spaces every 4 characters
    if provider in ("Gmail", "Yahoo") or "gmail.com" in host_clean.lower() or "yahoo.com" in host_clean.lower():
        password = re.sub(r"\s+", "", raw_pw)
    else:
        password = raw_pw.strip()

    try:
        port_int = int(port)
    except (TypeError, ValueError):
        port_int = 993
    fetch_int = max(1, min(200, int(fetch_limit)))

    selected_folders = list(folders) if folders is not None else list(DEFAULT_SCAN_FOLDERS)
    return {
        "provider": provider,
        "host": host_clean,
        "port": port_int,
        "user": user,
        "password": password,
        "raw_password_had_spaces": had_spaces,
        "folder": (folder or "INBOX").strip() or "INBOX",
        "folders": selected_folders,
        "fetch_limit": fetch_int,
        "configured": bool(host_clean and user and password),
    }


def validate_imap_inputs(
    email_address: str,
    app_password: str,
    host: str,
    port: int = 993,
) -> tuple[bool, str]:
    """Validate user-supplied IMAP connection fields before attempting SSL login."""
    user = (email_address or "").strip()
    pw = (app_password or "").strip()
    host_clean = (host or "").strip()
    if not user:
        return False, "Please enter your email address."
    if not _EMAIL_RE.match(user):
        return False, "Please enter a valid email address (for example, name@gmail.com)."
    if not pw:
        return False, "Please enter your App Password (never use your main email password)."
    if not host_clean:
        return False, "Please provide the IMAP server hostname (e.g., imap.gmail.com)."
    if not (1 <= int(port) <= 65535):
        return False, "IMAP port must be between 1 and 65535 (SSL/TLS default is 993)."
    return True, ""


def classify_imap_error(
    exc: Exception,
    *,
    host: str,
    port: int = 993,
    provider: str = "",
    raw_password_had_spaces: bool = False,
) -> str:
    """Convert raw IMAP/network/SSL exceptions into clear, safe user guidance (never leaks password)."""
    detail = str(exc or "").strip()
    low = detail.lower()
    space_tip = " Also make sure no extra spaces were copied into the App Password." if raw_password_had_spaces else ""

    if isinstance(exc, imaplib.IMAP4.error):
        if any(tok in low for tok in ("imap", "not enabled", "disabled")):
            return (
                f"IMAP appears to be disabled on your {provider or 'email'} account. "
                "Enable IMAP in your mailbox settings (e.g., Gmail → Settings → Forwarding and POP/IMAP → Enable IMAP) and try again."
            )
        if any(
            tok in low
            for tok in (
                "application-specific",
                "app password",
                "invalid credentials",
                "authenticationfailed",
                "authenticate",
                "login failed",
                "web login",
                "username and password not accepted",
                "logon failure",
            )
        ):
            if provider == "Gmail" or "gmail.com" in host.lower():
                return (
                    "Gmail rejected the login. Turn on 2-Step Verification and generate a fresh 16-character App Password "
                    f"(do not use your regular Gmail password).{space_tip}"
                )
            if provider == "Outlook / Hotmail" or "office365" in host.lower() or "outlook" in host.lower():
                return (
                    "Outlook rejected the IMAP login. Ensure IMAP is enabled and use an App Password (or note that some Microsoft accounts require OAuth2 instead of basic IMAP password login)."
                    f"{space_tip}"
                )
            if provider == "Yahoo" or "yahoo" in host.lower():
                return (
                    "Yahoo rejected the login. Generate a Yahoo App Password under Account Security "
                    f"(regular passwords are not accepted by IMAP).{space_tip}"
                )
            return (
                f"Login failed on {host}. Double-check your email address, App Password, and whether IMAP access is enabled.{space_tip}"
            )
        if any(tok in low for tok in ("select", "mailbox", "folder", "nonexistent")):
            return f"Connected to {host}, but could not open the mailbox folder in read-only mode ({detail})."
        return f"IMAP server error from {host}: {detail or 'Authentication or command failed.'}{space_tip}"

    if isinstance(exc, socket.gaierror):
        return f"Could not resolve IMAP server '{host}'. Check the server hostname and your internet connection."
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return f"Connection to {host}:{port} timed out. Check your internet connection, VPN, or firewall blocking port {port}."
    if isinstance(exc, ssl.SSLError):
        return f"SSL/TLS handshake failed with {host}:{port}. Confirm the host supports IMAP over SSL (port 993)."
    if isinstance(exc, (ConnectionRefusedError, OSError)):
        return f"Could not reach {host}:{port}. Verify the IMAP host/port and that outbound SSL connections are allowed."
    return f"Unexpected error connecting to {host}:{port} — {type(exc).__name__}: {detail}"


class ReadOnlyIMAPConnector:
    """SSL/TLS read-only IMAP client that fetches via BODY.PEEK[] without altering mail flags."""

    def __init__(self, config: dict[str, Any] | None = None, timeout: int = 20) -> None:
        self.config = config or get_imap_config()
        self.timeout = timeout
        self._conn: imaplib.IMAP4_SSL | None = None

    def __repr__(self) -> str:
        return (
            f"ReadOnlyIMAPConnector(host={self.config.get('host')!r}, "
            f"port={self.config.get('port')!r}, user={self.config.get('user')!r}, "
            f"folder={self.config.get('folder')!r})"
        )

    def connect(self) -> None:
        if not self.config.get("configured"):
            raise IMAPConnectionError(
                "IMAP credentials are missing. Enter your Email Address and App Password to connect."
            )
        host = str(self.config["host"])
        port = int(self.config["port"])
        provider = str(self.config.get("provider", ""))
        had_spaces = bool(self.config.get("raw_password_had_spaces", False))
        conn: imaplib.IMAP4_SSL | None = None
        try:
            ssl_ctx = ssl.create_default_context()
            conn = imaplib.IMAP4_SSL(
                host=host,
                port=port,
                ssl_context=ssl_ctx,
                timeout=self.timeout,
            )
            conn.login(self.config["user"], self.config["password"])
            status, _ = conn.select(self.config["folder"], readonly=True)
            if status != "OK":
                raise IMAPConnectionError(
                    f"Connected to {host}, but could not open folder '{self.config['folder']}' in read-only mode."
                )
            self._conn = conn
        except IMAPConnectionError:
            if conn is not None:
                try:
                    conn.logout()
                except Exception:
                    pass
            raise
        except Exception as exc:
            if conn is not None:
                try:
                    conn.logout()
                except Exception:
                    pass
            friendly = classify_imap_error(
                exc,
                host=host,
                port=port,
                provider=provider,
                raw_password_had_spaces=had_spaces,
            )
            raise IMAPConnectionError(friendly) from None

    def list_available_folders(self) -> list[tuple[str, str]]:
        """Return list of (flags_lower, mailbox_name) reported by IMAP LIST."""
        if self._conn is None:
            raise IMAPConnectionError("IMAP connection is not open.")
        try:
            status, raw_list = self._conn.list()
        except Exception:
            return []
        if status != "OK" or not raw_list:
            return []
        folders: list[tuple[str, str]] = []
        for item in raw_list:
            parsed = _parse_imap_list_line(item)
            if parsed is not None:
                folders.append(parsed)
        return folders

    def resolve_scan_folders(self, folders: list[str] | None = None) -> list[tuple[str, str]]:
        r"""Check which requested folders exist via imap.list(); fall back to Spam/Junk/\Junk for non-Gmail."""
        requested = list(folders) if folders is not None else list(DEFAULT_SCAN_FOLDERS)
        available = self.list_available_folders()
        if not available:
            return [(f, normalize_folder_label(f)) for f in requested]

        by_lower = {name.lower(): (flags, name) for flags, name in available}
        junk_flagged = [name for flags, name in available if "\\junk" in flags]
        resolved: list[tuple[str, str]] = []
        seen_lower: set[str] = set()

        def _add(server_name: str, label: str) -> None:
            key = server_name.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                resolved.append((server_name, label))

        for req in requested:
            req_l = req.strip().lower()
            if req_l in by_lower:
                _, real_name = by_lower[req_l]
                _add(real_name, normalize_folder_label(real_name))
                continue

            # If a Spam/Junk folder was requested but doesn't exist verbatim, try common fallbacks
            if any(tok in req_l for tok in ("spam", "junk", "bulk")):
                found = ""
                for candidate in SPAM_FOLDER_FALLBACKS:
                    if candidate.lower() in by_lower:
                        found = by_lower[candidate.lower()][1]
                        break
                if not found and junk_flagged:
                    found = junk_flagged[0]
                if found:
                    _add(found, "SPAM")

        if not resolved:
            if "inbox" in by_lower:
                _add(by_lower["inbox"][1], "INBOX")
            else:
                _add("INBOX", "INBOX")
        return resolved

    def select_folder(self, folder: str) -> bool:
        """Select a mailbox folder in strict read-only mode."""
        if self._conn is None:
            raise IMAPConnectionError("IMAP connection is not open.")
        try:
            status, _ = self._conn.select(_quote_imap_mailbox(folder), readonly=True)
            return status == "OK"
        except Exception:
            return False

    def list_recent_uids(self, limit: int | None = None, *, newest_first: bool = True) -> list[str]:
        if self._conn is None:
            raise IMAPConnectionError("IMAP connection is not open.")
        fetch_limit = limit or int(self.config.get("fetch_limit", 20))
        status, data = self._conn.uid("SEARCH", None, "ALL")
        if status != "OK" or not data or not data[0]:
            return []
        all_uids = [u.decode("ascii", errors="ignore") for u in data[0].split() if u]
        recent = all_uids[-fetch_limit:]
        return list(reversed(recent)) if newest_first else recent

    def fetch_message_peek(
        self,
        uid: str,
        *,
        mailbox: str | None = None,
        folder_label: str | None = None,
    ) -> EmailMessageData | None:
        """Fetch raw message bytes using BODY.PEEK[] so unread state is preserved."""
        if self._conn is None:
            raise IMAPConnectionError("IMAP connection is not open.")
        status, msg_data = self._conn.uid("FETCH", str(uid), "(BODY.PEEK[])")
        if status != "OK" or not msg_data:
            return None
        raw_bytes: bytes | None = None
        for item in msg_data:
            if isinstance(item, tuple) and len(item) >= 2 and isinstance(item[1], (bytes, bytearray)):
                raw_bytes = bytes(item[1])
                break
        if raw_bytes is None:
            return None
        mbox = mailbox or str(self.config.get("folder", "INBOX"))
        label = folder_label or normalize_folder_label(mbox)
        return parse_eml_bytes(
            raw_bytes,
            uid=str(uid),
            mailbox=mbox,
            folder=label,
            account=self.config["user"],
            source="imap",
        )

    def fetch_latest_from_folders(
        self,
        folders: list[str] | None = None,
        limit_per_folder: int | None = None,
    ) -> list[EmailMessageData]:
        """Fetch the latest N emails per existing folder via BODY.PEEK[], deduplicated by Message-ID."""
        limit_n = int(limit_per_folder or self.config.get("fetch_limit", 20))
        targets = self.resolve_scan_folders(folders)
        seen_msg_ids: set[str] = set()
        results: list[EmailMessageData] = []
        for server_folder, folder_label in targets:
            if not self.select_folder(server_folder):
                continue
            for uid in self.list_recent_uids(limit=limit_n, newest_first=True):
                msg = self.fetch_message_peek(uid, mailbox=server_folder, folder_label=folder_label)
                if msg is None:
                    continue
                dedup_key = (msg.message_id or "").strip().lower()
                if dedup_key:
                    if dedup_key in seen_msg_ids:
                        continue
                    seen_msg_ids.add(dedup_key)
                results.append(msg)
        return results

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            try:
                self._conn.logout()
            except Exception:
                pass
            self._conn = None

    def __enter__(self) -> "ReadOnlyIMAPConnector":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
