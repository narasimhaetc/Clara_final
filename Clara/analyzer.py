"""Stage 5: Sender verification, lookalike bank domain detection, NLP cues, static URL & attachment analysis."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from email.utils import parseaddr
from typing import Any
from functools import lru_cache
from urllib.parse import urlparse

from bank_filter import FilteredEmailContent
from email_connector import EmailMessageData

# Curated catalog of official bank & payment brand domains
OFFICIAL_BANK_DOMAINS: dict[str, list[str]] = {
    "hdfc": ["hdfcbank.com", "hdfcbank.net"],
    "icici": ["icicibank.com"],
    "sbi": ["sbi.co.in", "onlinesbi.sbi", "onlinesbi.com"],
    "state bank": ["sbi.co.in", "onlinesbi.sbi", "onlinesbi.com"],
    "axis": ["axisbank.com", "axisbank.co.in"],
    "kotak": ["kotak.com", "kotakbank.com"],
    "pnb": ["pnbindia.in", "netpnb.com"],
    "punjab national": ["pnbindia.in"],
    "bank of baroda": ["bankofbaroda.in", "bankofbaroda.com"],
    "canara": ["canarabank.com"],
    "union bank": ["unionbankofindia.co.in"],
    "indusind": ["indusind.com"],
    "idfc": ["idfcfirstbank.com"],
    "yes bank": ["yesbank.in"],
    "hsbc": ["hsbc.co.in", "hsbc.com", "hsbc.co.uk"],
    "citi": ["citibank.com", "citi.com", "online.citibank.co.in"],
    "chase": ["chase.com", "jpmorganchase.com"],
    "bank of america": ["bankofamerica.com", "bofa.com"],
    "wells fargo": ["wellsfargo.com"],
    "barclays": ["barclays.co.uk", "barclays.com"],
    "standard chartered": ["sc.com", "standardchartered.com"],
    "paypal": ["paypal.com"],
    "amex": ["americanexpress.com"],
    "american express": ["americanexpress.com"],
    "paytm": ["paytm.com"],
    "phonepe": ["phonepe.com"],
}

ALL_OFFICIAL_DOMAINS = sorted({d for ds in OFFICIAL_BANK_DOMAINS.values() for d in ds})

FREE_EMAIL_DOMAINS = {
    "gmail.com",
    "googlemail.com",
    "yahoo.com",
    "yahoo.co.in",
    "yahoo.in",
    "outlook.com",
    "hotmail.com",
    "live.com",
    "msn.com",
    "icloud.com",
    "me.com",
    "aol.com",
    "proton.me",
    "protonmail.com",
    "rediffmail.com",
    "yandex.com",
    "zoho.com",
}

_BANK_DEBIT_CLAIM_RE = re.compile(
    r"\b(?:hdfc|sbi|state bank|icici|axis|kotak|pnb|bank of baroda|canara|indusind|idfc|yes bank|"
    r"citibank|hsbc|barclays|chase|paypal|paytm|phonepe|"
    r"debited|debit alert|imps|upi|neft|rtgs|unauthorized (?:transaction|debit|charge))\b",
    re.I,
)
_KYC_MENTION_RE = re.compile(
    r"\b(?:re-?kyc|verify\s+(?:your\s+)?kyc|update\s+(?:your\s+)?kyc|complete\s+(?:your\s+)?kyc|submit\s+(?:your\s+)?kyc|kyc)\b",
    re.I,
)
_OTP_SECRET_RE = re.compile(
    r"\b(?:otp|one[- ]time[- ]password|cvv|mpin|atm\s*pin|pin|password)\b",
    re.I,
)
_SAFETY_DISCLAIMER_RE = re.compile(
    r"(?:never|do\s+not|don't|will\s+not|won't|does\s+not|doesn't)\s+(?:ever\s+)?(?:ask|request|share|send|disclose|call|email)\b[^.\n]{0,140}",
    re.I,
)

URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "cutt.ly", "rb.gy", "shorturl.at", "tiny.cc", "rebrand.ly", "lnkd.in", "s.id",
}

RISKY_TLDS = {
    ".xyz", ".top", ".click", ".zip", ".tk", ".ml", ".ga", ".cf", ".gq",
    ".work", ".loan", ".info", ".rest", ".support", ".online", ".site", ".icu",
    ".buzz", ".monster", ".shop", ".club", ".live",
}

MULTI_PART_TLDS = {
    "co.in", "net.in", "org.in", "gov.in", "ac.in", "co.uk", "org.uk",
    "ac.uk", "com.au", "net.au", "co.jp", "com.sg", "com.br", "co.za",
}

RISKY_EXTENSIONS = {
    ".exe", ".scr", ".bat", ".cmd", ".ps1", ".js", ".jse", ".vbs", ".vbe",
    ".hta", ".msi", ".pif", ".com", ".jar", ".iso", ".img", ".lnk",
    ".zip", ".rar", ".7z", ".html", ".htm", ".svg", ".docm", ".xlsm", ".pptm",
}

SUSPICIOUS_URL_PATH_WORDS = {
    "verify", "kyc", "login", "signin", "secure", "update", "confirm", "unlock",
    "reactivate", "suspend", "blocked", "otp", "pan", "aadhaar", "auth", "wallet", "reset",
}

_URL_RE = re.compile(
    r"(?i)\b((?:https?://|www\.)[^\s<>\"'\)\]]+)",
)
_EMAIL_IN_TEXT_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")

# NLP cue categories with compiled patterns
NLP_CUE_PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    "urgency": [
        ("Urgency threat", re.compile(r"\b(?:immediately|urgent(?:ly)?|right away|asap|act now|final (?:warning|notice)|last chance|blocked|suspended|freeze|frozen)\b", re.I)),
        ("Time pressure", re.compile(r"\bwithin\s+\d+\s*(?:hours?|hrs?|minutes?|mins?|days?)\b", re.I)),
        ("Deadline cue", re.compile(r"\b(?:expire[sd]? today|today only|before midnight|avoid suspension|immediate action|action required)\b", re.I)),
    ],
    "otp_credential": [
        ("OTP request", re.compile(r"\b(?:share|send|provide|enter|verify|submit)\s+(?:your\s+)?(?:otp|one[- ]time[- ]password)\b", re.I)),
        ("Credential lure", re.compile(r"\b(?:enter|verify|share|provide|update|confirm)\s+(?:your\s+)?(?:pin|cvv|password|mpin|netbanking password|card details|debit card number|login credentials|pan)\b", re.I)),
        ("Credential term", re.compile(r"\b(?:share otp|enter otp|login now|verify now|click (?:here|below) to (?:verify|login|confirm|cancel|stop))\b", re.I)),
        ("Sensitive card/PIN ask", re.compile(r"\b(?:your|enter|provide|share|submit|confirm)\s+(?:atm\s+)?(?:cvv|mpin|atm pin)\b", re.I)),
    ],
    "kyc_threat": [
        ("Account freeze threat", re.compile(r"\b(?:account|a/c|card)\s+(?:will be |has been |is )?(?:blocked|suspended|frozen|deactivated|terminated|on hold|restricted)\b", re.I)),
        ("KYC lure", re.compile(r"\b(?:kyc\s+(?:expired|pending|suspended|update|verification|incomplete)|re-?kyc|verify\s+(?:your\s+)?kyc|update\s+(?:your\s+)?kyc|complete\s+(?:your\s+)?kyc|kyc)\b", re.I)),
        ("Unauthorized debit scare", re.compile(r"\b(?:unauthorized|suspicious|fraudulent)\s+(?:transaction|debit|activity|charge|login|transfer)\b", re.I)),
        ("Cancel/reverse lure", re.compile(r"\b(?:if (?:this was )?not you|did not authorize|cancel (?:this |the )?(?:transaction|debit)|stop (?:this |the )?debit|reverse (?:this |the )?charge)\b", re.I)),
    ],
    "generic_greeting": [
        ("Generic greeting", re.compile(r"\b(?:dear\s+(?:valued\s+)?(?:customer|user|client|account\s*holder|member|sir/madam|bank\s*customer)|hello\s+customer)\b", re.I)),
    ],
}


def is_free_email_domain(domain: str) -> bool:
    reg = get_registrable_domain(domain)
    return bool(reg and reg in FREE_EMAIL_DOMAINS)


def is_exact_official_bank_domain(domain: str) -> bool:
    """Strictly match exact official bank domains (e.g., hdfcbank.com, hdfcbank.net, sbi.co.in)."""
    host = (domain or "").strip().lower().strip(".")
    return bool(host and host in ALL_OFFICIAL_DOMAINS)


def has_non_disclaimer_otp_secret(text: str) -> bool:
    """Detect OTP/CVV/PIN/MPIN/password mentions while ignoring standard bank safety disclaimers."""
    if not text:
        return False
    scrubbed = _SAFETY_DISCLAIMER_RE.sub(" ", text)
    return bool(_OTP_SECRET_RE.search(scrubbed))


def normalize_homoglyphs(text: str) -> str:
    """Fold common lookalike character substitutions for domain similarity checks."""
    s = text.lower()
    s = s.replace("rn", "m").replace("vv", "w")
    return s.translate(str.maketrans({"0": "o", "1": "l", "3": "e", "5": "s", "@": "a", "|": "l"}))


def extract_domain_from_email(addr_or_raw: str) -> tuple[str, str]:
    """Return (email_address, domain) cleanly from a header string."""
    if not addr_or_raw:
        return "", ""
    _, addr = parseaddr(addr_or_raw)
    if not addr and "@" in addr_or_raw:
        m = _EMAIL_IN_TEXT_RE.search(addr_or_raw)
        addr = m.group(0) if m else ""
    addr = addr.strip().lower()
    domain = addr.split("@", 1)[1].strip("<>[] ") if "@" in addr else ""
    return addr, domain


def get_registrable_domain(host: str) -> str:
    """Approximate eTLD+1 cleanly without external network/PSL dependencies."""
    host = (host or "").strip().lower().strip(".")
    if not host:
        return ""
    if ":" in host and not host.startswith("["):
        host = host.split(":", 1)[0]
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass
    parts = [p for p in host.split(".") if p]
    if len(parts) <= 2:
        return ".".join(parts)
    last_two = ".".join(parts[-2:])
    if last_two in MULTI_PART_TLDS and len(parts) >= 3:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _is_official_domain(host: str) -> bool:
    reg = get_registrable_domain(host)
    if not reg:
        return False
    return reg in ALL_OFFICIAL_DOMAINS or any(reg.endswith("." + d) for d in ALL_OFFICIAL_DOMAINS)


@lru_cache(maxsize=8192)
def check_lookalike_domain(domain: str) -> dict[str, Any]:
    """Compare a domain against official bank domains using exact, homoglyph, and edit similarity."""
    host = (domain or "").strip().lower().strip(".")
    reg = get_registrable_domain(host)
    result: dict[str, Any] = {
        "domain": host,
        "registrable_domain": reg,
        "is_official": False,
        "is_lookalike": False,
        "matched_brand": "",
        "closest_official": "",
        "similarity": 0.0,
        "reason": "",
    }
    if not reg:
        return result

    if _is_official_domain(reg):
        result["is_official"] = True
        result["closest_official"] = reg
        result["similarity"] = 1.0
        return result

    # Skip IP hosts here (flagged separately)
    try:
        ipaddress.ip_address(reg)
        return result
    except ValueError:
        pass

    norm_host = normalize_homoglyphs(host)
    # Also check alternate '1' -> 'i' homoglyph (e.g., sb1 -> sbi, c1ti -> citi)
    norm_host_i = host.lower().replace("rn", "m").replace("vv", "w").translate(
        str.maketrans({"0": "o", "1": "i", "3": "e", "5": "s", "@": "a", "|": "i"})
    )
    reg_stem = reg.split(".", 1)[0]
    norm_stem = normalize_homoglyphs(reg_stem)

    # Check brand-lure substrings in non-official domain or subdomain
    for brand, official_list in OFFICIAL_BANK_DOMAINS.items():
        b_token = brand.replace(" ", "")
        if len(b_token) >= 3 and (
            b_token in norm_host.replace("-", "")
            or b_token in norm_host_i.replace("-", "")
        ):
            result["is_lookalike"] = True
            result["matched_brand"] = brand
            result["closest_official"] = official_list[0]
            result["similarity"] = max(
                SequenceMatcher(None, norm_stem, official_list[0].split(".", 1)[0]).ratio(),
                0.85,
            )
            result["reason"] = f"Contains brand '{brand}' on non-official domain '{reg}' (official: {official_list[0]})"
            return result

    # Check edit similarity against official domain stems
    best_sim = 0.0
    best_official = ""
    for off in ALL_OFFICIAL_DOMAINS:
        off_stem = off.split(".", 1)[0]
        sim_raw = SequenceMatcher(None, reg_stem, off_stem).ratio()
        sim_norm = SequenceMatcher(None, norm_stem, off_stem).ratio()
        sim = max(sim_raw, sim_norm)
        if sim > best_sim:
            best_sim = sim
            best_official = off

    result["closest_official"] = best_official
    result["similarity"] = round(best_sim, 3)
    if best_sim >= 0.78 and reg != best_official:
        result["is_lookalike"] = True
        result["reason"] = (
            f"Domain '{reg}' closely resembles official domain '{best_official}' ({best_sim:.0%} similar)"
        )
    return result


def _extract_auth_token(header_val: str, mechanism: str) -> str:
    m = re.search(rf"\b{mechanism}\s*=\s*(pass|fail|softfail|neutral|none|temperror|permerror|hardfail)\b", header_val, re.I)
    return m.group(1).lower() if m else ""


def extract_auth_headers(msg: EmailMessageData) -> dict[str, str]:
    """Extract normalized SPF, DKIM, and DMARC statuses from email headers."""
    if not msg.has_headers and not msg.headers:
        return {"spf": "unknown", "dkim": "unknown", "dmarc": "unknown"}

    auth_results = " ; ".join(
        msg.headers.get("authentication-results", [])
        + msg.headers.get("arc-authentication-results", [])
    )
    received_spf = " ; ".join(msg.headers.get("received-spf", []))
    has_dkim_sig = bool(msg.headers.get("dkim-signature"))

    spf = _extract_auth_token(auth_results, "spf")
    if not spf and received_spf:
        m = re.match(r"\s*(pass|fail|softfail|neutral|none|temperror|permerror)", received_spf, re.I)
        spf = m.group(1).lower() if m else ""
    dkim = _extract_auth_token(auth_results, "dkim")
    if not dkim:
        dkim = "present_unverified" if has_dkim_sig else "none"
    dmarc = _extract_auth_token(auth_results, "dmarc")

    return {
        "spf": spf or "unknown",
        "dkim": dkim or "unknown",
        "dmarc": dmarc or "unknown",
    }


def _host_from_url(raw_url: str) -> tuple[str, Any]:
    normalized = raw_url.strip().rstrip(".,;:!?)>]\"'")
    if normalized.lower().startswith("www."):
        normalized = "http://" + normalized
    try:
        parsed = urlparse(normalized)
        host = (parsed.hostname or "").lower().strip(".")
        return host, parsed
    except ValueError:
        return "", None


def analyze_url_static(raw_url: str, anchor_text: str = "") -> dict[str, Any]:
    """Perform strictly static URL inspection (NEVER fetches or opens the URL)."""
    url_clean = raw_url.strip().rstrip(".,;:!?)>]\"'")
    host, parsed = _host_from_url(url_clean)
    reg_domain = get_registrable_domain(host)
    flags: list[str] = []

    if parsed is not None and parsed.scheme.lower() == "http":
        flags.append("INSECURE_HTTP")
    if "@" in url_clean.split("?", 1)[0]:
        flags.append("AT_USERINFO_TRICK")

    is_ip = False
    if host:
        try:
            ipaddress.ip_address(host)
            is_ip = True
            flags.append("IP_ADDRESS_HOST")
        except ValueError:
            pass

    if "xn--" in host or any(ord(c) > 127 for c in host):
        flags.append("PUNYCODE_IDN")

    if reg_domain in URL_SHORTENERS or host in URL_SHORTENERS:
        flags.append("URL_SHORTENER")

    for tld in RISKY_TLDS:
        if host.endswith(tld):
            flags.append("RISKY_TLD")
            break

    if not is_ip and host.count(".") >= 3:
        flags.append("EXCESSIVE_SUBDOMAINS")
    if host.count("-") >= 2:
        flags.append("EXCESSIVE_HYPHENS")
    if len(url_clean) >= 95:
        flags.append("LONG_URL")

    path_query = f"{parsed.path} {parsed.query}".lower() if parsed is not None else ""
    if any(w in path_query for w in SUSPICIOUS_URL_PATH_WORDS) and not _is_official_domain(host):
        flags.append("SUSPICIOUS_PATH_KEYWORD")

    lookalike = check_lookalike_domain(host) if host and not is_ip else {"is_lookalike": False, "is_official": False, "reason": ""}
    if lookalike.get("is_lookalike"):
        flags.append("LOOKALIKE_BANK_DOMAIN")
        # Distinguish brand stuffed into subdomain of unrelated domain
        if reg_domain and lookalike.get("matched_brand"):
            b_tok = lookalike["matched_brand"].replace(" ", "")
            subdomain_part = host[: -len(reg_domain)].strip(".") if host.endswith(reg_domain) else ""
            if b_tok in normalize_homoglyphs(subdomain_part).replace("-", ""):
                flags.append("BRAND_IN_SUBDOMAIN")

    # Anchor text vs actual href domain mismatch
    anchor_mismatch = False
    if anchor_text:
        anchor_urls = _URL_RE.findall(anchor_text)
        anchor_domain_match = re.search(r"\b([a-zA-Z0-9\-]+\.(?:com|in|co\.in|net|org|co\.uk))\b", anchor_text)
        claimed_host = ""
        if anchor_urls:
            claimed_host, _ = _host_from_url(anchor_urls[0])
        elif anchor_domain_match:
            claimed_host = anchor_domain_match.group(1).lower()
        if claimed_host:
            claimed_reg = get_registrable_domain(claimed_host)
            if claimed_reg and reg_domain and claimed_reg != reg_domain:
                anchor_mismatch = True
                flags.append("ANCHOR_TEXT_MISMATCH")

    # Deduplicate flags preserving order
    unique_flags = list(dict.fromkeys(flags))
    high_flags = {
        "IP_ADDRESS_HOST", "PUNYCODE_IDN", "AT_USERINFO_TRICK",
        "LOOKALIKE_BANK_DOMAIN", "ANCHOR_TEXT_MISMATCH", "BRAND_IN_SUBDOMAIN",
    }
    if any(f in high_flags for f in unique_flags):
        risk = "HIGH"
    elif unique_flags:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "url": url_clean,
        "host": host,
        "registrable_domain": reg_domain,
        "anchor_text": anchor_text[:120],
        "anchor_mismatch": anchor_mismatch,
        "is_official": bool(lookalike.get("is_official")),
        "lookalike_reason": lookalike.get("reason", ""),
        "flags": unique_flags,
        "risk": risk,
    }


def extract_nlp_cues(text: str) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """Extract NLP phishing cue counts and exact character spans for highlighting."""
    counts = {k: 0 for k in NLP_CUE_PATTERNS}
    spans: list[dict[str, Any]] = []
    if not text:
        return counts, spans

    for category, patterns in NLP_CUE_PATTERNS.items():
        for label, pat in patterns:
            for m in pat.finditer(text):
                counts[category] += 1
                spans.append(
                    {
                        "start": m.start(),
                        "end": m.end(),
                        "text": m.group(0),
                        "category": category,
                        "label": label,
                    }
                )

    # Sort and remove strictly duplicate overlapping spans
    spans.sort(key=lambda s: (s["start"], -(s["end"] - s["start"])))
    deduped: list[dict[str, Any]] = []
    last_end = -1
    for sp in spans:
        if sp["start"] >= last_end:
            deduped.append(sp)
            last_end = sp["end"]
    return counts, deduped


def analyze_attachments(attachments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flag risky attachment extensions and double-extension masquerading."""
    flagged: list[dict[str, Any]] = []
    for att in attachments:
        filename = str(att.get("filename", "")).strip()
        lower = filename.lower()
        flags: list[str] = []

        parts = lower.split(".")
        ext = f".{parts[-1]}" if len(parts) >= 2 else ""
        if ext in RISKY_EXTENSIONS:
            flags.append(f"RISKY_EXTENSION({ext})")
        if len(parts) >= 3 and parts[-2] in {"pdf", "doc", "docx", "xls", "xlsx", "jpg", "png", "txt"}:
            if ext in RISKY_EXTENSIONS:
                flags.append("DOUBLE_EXTENSION_MASQUERADE")

        flagged.append(
            {
                "filename": filename,
                "content_type": att.get("content_type", ""),
                "size": int(att.get("size", 0)),
                "flags": flags,
                "risk": "HIGH" if any("DOUBLE_EXTENSION" in f or ext in {".exe", ".scr", ".bat", ".js", ".vbs", ".hta", ".cmd", ".ps1"} for f in flags) else ("MEDIUM" if flags else "LOW"),
            }
        )
    return flagged


@dataclass
class AnalysisReport:
    auth_status: dict[str, str]
    from_domain: str
    reply_to_domain: str
    return_path_domain: str
    reply_to_mismatch: bool
    return_path_mismatch: bool
    display_name_spoofing: bool
    display_name_reason: str
    sender_lookalike: dict[str, Any]
    nlp_counts: dict[str, int]
    highlighted_spans: list[dict[str, Any]]
    urls: list[dict[str, Any]]
    url_flag_summary: dict[str, int]
    hidden_html_flags: list[str]
    zero_width_count: int
    attachments: list[dict[str, Any]]
    risky_attachment_count: int
    is_free_email_sender: bool = False
    is_exact_official_sender: bool = False
    bank_debit_claim_present: bool = False
    otp_secret_mention_non_disclaimer: bool = False
    kyc_request_present: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_email(msg: EmailMessageData, filtered: FilteredEmailContent) -> AnalysisReport:
    """Run complete Stage 5 static security, header, NLP, URL, HTML, and attachment analysis."""
    auth_status = extract_auth_headers(msg)

    _, from_domain = extract_domain_from_email(msg.sender_email or msg.sender_raw)
    _, reply_to_domain = extract_domain_from_email(msg.reply_to_raw)
    _, return_path_domain = extract_domain_from_email(msg.return_path_raw)

    from_reg = get_registrable_domain(from_domain)
    reply_reg = get_registrable_domain(reply_to_domain)
    ret_reg = get_registrable_domain(return_path_domain)

    reply_to_mismatch = bool(from_reg and reply_reg and from_reg != reply_reg)
    return_path_mismatch = bool(from_reg and ret_reg and from_reg != ret_reg)

    # Display-name spoofing checks
    display_name_spoofing = False
    display_name_reason = ""
    disp_lower = (msg.sender_display or "").lower()
    if disp_lower and from_reg:
        # 1. Embedded email in display name differing from sender address
        emb = _EMAIL_IN_TEXT_RE.search(msg.sender_display)
        if emb and emb.group(0).lower() != (msg.sender_email or "").lower():
            display_name_spoofing = True
            display_name_reason = f"Display name embeds '{emb.group(0)}' which differs from sender '{msg.sender_email}'"
        # 2. Brand name claimed in display name while domain is not official for that brand
        if not display_name_spoofing:
            for brand, official_list in OFFICIAL_BANK_DOMAINS.items():
                if brand in disp_lower:
                    if not any(from_reg == d or from_reg.endswith("." + d) for d in official_list):
                        display_name_spoofing = True
                        display_name_reason = (
                            f"Display name claims '{msg.sender_display}' ({brand.title()}) "
                            f"but domain '{from_reg}' is not official ({official_list[0]})"
                        )
                        break

    sender_lookalike = check_lookalike_domain(from_domain)

    # Extract URLs from both anchor tags and raw cleaned text (deduplicated)
    seen_urls: set[str] = set()
    url_results: list[dict[str, Any]] = []
    for anchor in filtered.anchor_links:
        href = anchor.get("href", "").strip()
        if not href.lower().startswith(("http://", "https://", "www.")):
            continue
        key = href.lower().rstrip("/")
        if key in seen_urls:
            continue
        seen_urls.add(key)
        url_results.append(analyze_url_static(href, anchor_text=anchor.get("text", "")))

    for m in _URL_RE.findall(filtered.cleaned_text):
        clean = m.strip().rstrip(".,;:!?)>]\"'")
        key = clean.lower().rstrip("/")
        if key in seen_urls:
            continue
        seen_urls.add(key)
        url_results.append(analyze_url_static(clean))

    url_flag_summary: dict[str, int] = {}
    for ur in url_results:
        for fl in ur["flags"]:
            url_flag_summary[fl] = url_flag_summary.get(fl, 0) + 1

    # Extract NLP cues on masked body so UI highlight offsets match displayed text exactly,
    # AND merge subject NLP cue counts so subject-line lures (e.g., "Urgent!") are never missed.
    body_nlp_counts, highlighted_spans = extract_nlp_cues(filtered.masked_text)
    subj_nlp_counts, _ = extract_nlp_cues(msg.subject or "")
    nlp_counts = {
        k: body_nlp_counts.get(k, 0) + subj_nlp_counts.get(k, 0)
        for k in set(body_nlp_counts) | set(subj_nlp_counts)
    }

    combined_text = f"{msg.subject or ''}\n{filtered.masked_text}"
    free_sender = is_free_email_domain(from_domain)
    exact_official_sender = is_exact_official_bank_domain(from_domain)
    bank_debit_claim = bool(_BANK_DEBIT_CLAIM_RE.search(combined_text))
    otp_secret_non_disc = has_non_disclaimer_otp_secret(combined_text)
    kyc_request = bool(_KYC_MENTION_RE.search(combined_text))

    att_results = analyze_attachments(msg.attachments)
    risky_att_count = sum(1 for a in att_results if a["flags"])

    return AnalysisReport(
        auth_status=auth_status,
        from_domain=from_domain,
        reply_to_domain=reply_to_domain,
        return_path_domain=return_path_domain,
        reply_to_mismatch=reply_to_mismatch,
        return_path_mismatch=return_path_mismatch,
        display_name_spoofing=display_name_spoofing,
        display_name_reason=display_name_reason,
        sender_lookalike=sender_lookalike,
        nlp_counts=nlp_counts,
        highlighted_spans=highlighted_spans,
        urls=url_results,
        url_flag_summary=url_flag_summary,
        hidden_html_flags=list(filtered.hidden_html_flags),
        zero_width_count=filtered.zero_width_count,
        attachments=att_results,
        risky_attachment_count=risky_att_count,
        is_free_email_sender=free_sender,
        is_exact_official_sender=exact_official_sender,
        bank_debit_claim_present=bank_debit_claim,
        otp_secret_mention_non_disclaimer=otp_secret_non_disc,
        kyc_request_present=kyc_request,
    )
