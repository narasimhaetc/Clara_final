"""Shared deterministic numeric feature schema used across classical training, quantum training, and XAI."""

from __future__ import annotations

import ipaddress
import re
from typing import Any
from urllib.parse import urlparse

import numpy as np

from analyzer import (
    RISKY_TLDS,
    URL_SHORTENERS,
    check_lookalike_domain,
    extract_domain_from_email,
    get_registrable_domain,
)

NUMERIC_FEATURE_NAMES: list[str] = [
    "body_length",
    "subject_length",
    "url_count",
    "has_url",
    "ip_url_count",
    "shortener_url_count",
    "insecure_http_count",
    "suspicious_tld_count",
    "punycode_url_count",
    "lookalike_domain_flag",
    "urgency_cue_count",
    "otp_credential_cue_count",
    "kyc_threat_cue_count",
    "generic_greeting_flag",
    "uppercase_ratio",
    "exclamation_count",
    "currency_symbol_count",
    "digit_ratio",
]

FEATURE_LABELS: dict[str, str] = {
    "body_length": "Body length (chars)",
    "subject_length": "Subject length (chars)",
    "url_count": "Number of URLs",
    "has_url": "Contains link",
    "ip_url_count": "IP-address URLs",
    "shortener_url_count": "Shortened URLs",
    "insecure_http_count": "Insecure HTTP links",
    "suspicious_tld_count": "Risky TLD links",
    "punycode_url_count": "Punycode/IDN links",
    "lookalike_domain_flag": "Lookalike bank domain",
    "urgency_cue_count": "Urgency language cues",
    "otp_credential_cue_count": "OTP/credential cues",
    "kyc_threat_cue_count": "KYC/freeze threat cues",
    "generic_greeting_flag": "Generic greeting",
    "uppercase_ratio": "Uppercase ratio",
    "exclamation_count": "Exclamation marks",
    "currency_symbol_count": "Currency mentions",
    "digit_ratio": "Digit density",
}

_URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"'\)\]]+")
_CURRENCY_RE = re.compile(r"(?i)(?:₹|\$|€|£|\b(?:rs\.?|inr|usd|eur|gbp)\b)")

_URGENCY_RE = re.compile(
    r"\b(?:immediately|urgent(?:ly)?|right away|asap|act now|final (?:warning|notice)|last chance|"
    r"within\s+\d+\s*(?:hours?|hrs?|minutes?|mins?|days?)|expire[sd]? today|today only|immediate action|action required)\b",
    re.I,
)
_OTP_CRED_RE = re.compile(
    r"\b(?:share|send|provide|enter|verify|submit|update|confirm)\s+(?:your\s+)?(?:otp|one[- ]time[- ]password|pin|cvv|password|mpin|card details|credentials|pan)\b|"
    r"\b(?:your|enter|provide|share|submit|confirm)\s+(?:atm\s+)?(?:cvv|mpin|atm pin)\b|"
    r"\b(?:share otp|enter otp|login now|verify now)\b",
    re.I,
)
_KYC_THREAT_RE = re.compile(
    r"\b(?:account|a/c|card)\s+(?:will be |has been |is )?(?:blocked|suspended|frozen|deactivated|terminated|on hold|restricted)\b|"
    r"\b(?:kyc\s+(?:expired|pending|suspended|update|verification|incomplete)|re-?kyc|update\s+(?:your\s+)?kyc|complete\s+(?:your\s+)?kyc)\b|"
    r"\b(?:unauthorized|suspicious|fraudulent)\s+(?:transaction|debit|activity|charge|login|transfer)\b",
    re.I,
)
_GENERIC_GREET_RE = re.compile(
    r"\b(?:dear\s+(?:valued\s+)?(?:customer|user|client|account\s*holder|member|sir/madam|bank\s*customer)|hello\s+customer)\b",
    re.I,
)


def extract_numeric_features(
    sender: str,
    subject: str,
    body: str,
    urls_hint: int | None = None,
) -> dict[str, float]:
    """Compute the exact 18 numeric features from raw email fields (shared train/serve)."""
    subj = str(subject or "")
    text = str(body or "")
    snd = str(sender or "")

    found_urls = _URL_RE.findall(text)
    url_count = len(found_urls)
    if urls_hint is not None and int(urls_hint) > 0 and url_count == 0:
        has_url = 1.0
    else:
        has_url = 1.0 if url_count > 0 else 0.0

    ip_count = 0
    shortener_count = 0
    insecure_http = 0
    risky_tld = 0
    punycode_count = 0
    lookalike_flag = 0

    for raw_u in found_urls:
        u = raw_u.rstrip(".,;:!?)>]\"'")
        if u.lower().startswith("www."):
            u = "http://" + u
        try:
            parsed = urlparse(u)
            host = (parsed.hostname or "").lower().strip(".")
            scheme = parsed.scheme.lower()
        except ValueError:
            host = ""
            scheme = "http" if u.lower().startswith("http://") else ""
        reg = get_registrable_domain(host)
        if scheme == "http":
            insecure_http += 1
        if host:
            try:
                ipaddress.ip_address(host)
                ip_count += 1
            except ValueError:
                pass
            if "xn--" in host or any(ord(c) > 127 for c in host):
                punycode_count += 1
            if reg in URL_SHORTENERS or host in URL_SHORTENERS:
                shortener_count += 1
            if any(host.endswith(t) for t in RISKY_TLDS):
                risky_tld += 1
            if lookalike_flag == 0 and check_lookalike_domain(host).get("is_lookalike"):
                lookalike_flag = 1

    if lookalike_flag == 0 and snd:
        _, from_dom = extract_domain_from_email(snd)
        if from_dom and check_lookalike_domain(from_dom).get("is_lookalike"):
            lookalike_flag = 1

    combined = f"{subj}\n{text}"
    urgency_count = len(_URGENCY_RE.findall(combined))
    otp_count = len(_OTP_CRED_RE.findall(combined))
    kyc_count = len(_KYC_THREAT_RE.findall(combined))
    generic_greet = 1.0 if _GENERIC_GREET_RE.search(combined) else 0.0

    alpha_chars = [c for c in combined if c.isalpha()]
    uppercase_ratio = (sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)) if alpha_chars else 0.0
    digit_ratio = (sum(1 for c in combined if c.isdigit()) / len(combined)) if combined else 0.0

    return {
        "body_length": float(min(len(text), 50000)),
        "subject_length": float(min(len(subj), 500)),
        "url_count": float(min(url_count, 50)),
        "has_url": has_url,
        "ip_url_count": float(min(ip_count, 10)),
        "shortener_url_count": float(min(shortener_count, 10)),
        "insecure_http_count": float(min(insecure_http, 20)),
        "suspicious_tld_count": float(min(risky_tld, 20)),
        "punycode_url_count": float(min(punycode_count, 10)),
        "lookalike_domain_flag": float(lookalike_flag),
        "urgency_cue_count": float(min(urgency_count, 20)),
        "otp_credential_cue_count": float(min(otp_count, 20)),
        "kyc_threat_cue_count": float(min(kyc_count, 20)),
        "generic_greeting_flag": generic_greet,
        "uppercase_ratio": float(round(uppercase_ratio, 5)),
        "exclamation_count": float(min(combined.count("!"), 50)),
        "currency_symbol_count": float(min(len(_CURRENCY_RE.findall(combined)), 30)),
        "digit_ratio": float(round(digit_ratio, 5)),
    }


def feature_dict_to_vector(feat_dict: dict[str, float]) -> np.ndarray:
    return np.array([float(feat_dict.get(name, 0.0)) for name in NUMERIC_FEATURE_NAMES], dtype=np.float32)


def clean_text_for_tfidf(subject: str, body: str) -> str:
    text = f"{subject or ''} {body or ''}"
    text = re.sub(r"https?://\S+", " URL_TOKEN ", text)
    text = re.sub(r"\b\d{4,}\b", " NUM_TOKEN ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
