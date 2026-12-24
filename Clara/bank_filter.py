"""Stage 4: Bank email identification, HTML cleaning, zero-width stripping, and account masking."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from bs4 import BeautifulSoup, Comment

# Zero-width, bidi override, and invisible formatting Unicode characters
ZERO_WIDTH_RE = re.compile(
    r"[\u200b\u200c\u200d\u200e\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad]"
)

# Boundary-matched single-word banking cues
BANK_WORD_KEYWORDS = [
    "debited",
    "credited",
    "debit",
    "credit",
    "upi",
    "imps",
    "neft",
    "rtgs",
    "card",
    "otp",
    "kyc",
    "bank",
    "banking",
    "netbanking",
    "account",
    "a/c",
    "acct",
    "transaction",
    "txn",
    "statement",
    "balance",
    "freeze",
    "frozen",
    "suspended",
    "ifsc",
    "atm",
    "cvv",
    "inr",
    "rupees",
    "payment",
    "beneficiary",
    "overdraft",
    "cheque",
    "wire",
    "wallet",
]

# Phrase cues for banking / financial transaction emails
BANK_PHRASE_KEYWORDS = [
    "debit alert",
    "credit alert",
    "account blocked",
    "account suspended",
    "account frozen",
    "unauthorized transaction",
    "unauthorized debit",
    "kyc update",
    "kyc expired",
    "kyc verification",
    "one time password",
    "wire transfer",
    "fund transfer",
    "available balance",
    "rs.",
    "₹",
]

_WORD_PATTERNS = [
    (kw, re.compile(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", re.IGNORECASE))
    for kw in BANK_WORD_KEYWORDS
]

# Patterns for sensitive account / card / secret masking
_CARD_RE = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_CONTEXT_ACCT_RE = re.compile(
    r"(?i)(\b(?:a/c|acct|account|acc|card|ending|no\.?)\s*(?:no\.?|number|#|:|-)?\s*(?:x|\*|•)*\s*)(\d{5,18})"
)
_STANDALONE_LONG_NUM_RE = re.compile(r"\b\d{11,18}\b")
_OTP_VALUE_RE = re.compile(r"(?i)(\b(?:otp|one[- ]time[- ]password|cvv|pin)\s*(?:is|:|-)?\s*)(\d{3,8})\b")

# Hidden HTML style cues
_HIDDEN_STYLE_PATTERNS = [
    ("display:none", re.compile(r"display\s*:\s*none", re.IGNORECASE)),
    ("visibility:hidden", re.compile(r"visibility\s*:\s*hidden", re.IGNORECASE)),
    ("opacity:0", re.compile(r"opacity\s*:\s*0(?:\.0+)?(?:\s|;|$)", re.IGNORECASE)),
    ("font-size:0", re.compile(r"font-size\s*:\s*0(?:px|pt|em|rem|%)?(?:\s|;|$)", re.IGNORECASE)),
    ("offscreen-indent", re.compile(r"text-indent\s*:\s*-\d{3,}", re.IGNORECASE)),
    (
        "white-text-style",
        re.compile(r"(?:^|;|\s)color\s*:\s*(?:#fff(?:fff)?|white|rgb\(\s*255\s*,\s*255\s*,\s*255\s*\))", re.IGNORECASE),
    ),
]


@dataclass
class FilteredEmailContent:
    is_bank_email: bool
    matched_keywords: list[str] = field(default_factory=list)
    cleaned_text: str = ""
    masked_text: str = ""
    zero_width_count: int = 0
    hidden_html_flags: list[str] = field(default_factory=list)
    anchor_links: list[dict[str, str]] = field(default_factory=list)
    has_html_form: bool = False
    has_html_script: bool = False
    masked_items_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_bank_email": self.is_bank_email,
            "matched_keywords": self.matched_keywords,
            "zero_width_count": self.zero_width_count,
            "hidden_html_flags": self.hidden_html_flags,
            "anchor_links": self.anchor_links,
            "has_html_form": self.has_html_form,
            "has_html_script": self.has_html_script,
            "masked_items_count": self.masked_items_count,
        }


def strip_zero_width(text: str) -> tuple[str, int]:
    """Remove invisible/zero-width Unicode characters and return (cleaned, count_removed)."""
    if not text:
        return "", 0
    matches = ZERO_WIDTH_RE.findall(text)
    if not matches:
        return text, 0
    return ZERO_WIDTH_RE.sub("", text), len(matches)


def inspect_and_clean_html(raw_html: str) -> dict[str, Any]:
    """Inspect HTML for hidden elements, scripts, forms, and anchor links before stripping tags."""
    if not raw_html:
        return {
            "text": "",
            "hidden_flags": [],
            "anchor_links": [],
            "has_form": False,
            "has_script": False,
        }

    soup = BeautifulSoup(raw_html, "html.parser")
    hidden_flags: list[str] = []
    anchor_links: list[dict[str, str]] = []

    has_script = bool(soup.find("script"))
    has_form = bool(soup.find("form"))
    if has_script:
        hidden_flags.append("embedded_script_tag")
    if has_form:
        hidden_flags.append("embedded_html_form")

    # Hidden input fields beyond benign defaults
    if soup.find("input", attrs={"type": re.compile(r"^hidden$", re.IGNORECASE)}):
        hidden_flags.append("hidden_input_field")

    # Check inline styles for hidden text tricks
    for tag in soup.find_all(style=True):
        style_val = str(tag.get("style", ""))
        for label, pattern in _HIDDEN_STYLE_PATTERNS:
            if pattern.search(style_val):
                tag_text = tag.get_text(" ", strip=True)
                if tag_text or label in ("display:none", "visibility:hidden", "opacity:0"):
                    if label not in hidden_flags:
                        hidden_flags.append(label)

    # Extract anchor text vs href pairs (never fetched!)
    for a_tag in soup.find_all("a", href=True):
        href = str(a_tag.get("href", "")).strip()
        text = a_tag.get_text(" ", strip=True)
        if href:
            anchor_links.append({"href": href, "text": text})

    # Inspect HTML comments for suspicious hidden text
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        c_text = str(comment).strip()
        if len(c_text) > 120:
            if "long_html_comment" not in hidden_flags:
                hidden_flags.append("long_html_comment")

    # Remove non-visible tags before extracting readable text
    for tag in soup(["script", "style", "noscript", "head"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    cleaned = "\n".join(ln for ln in lines if ln)
    return {
        "text": cleaned,
        "hidden_flags": hidden_flags,
        "anchor_links": anchor_links,
        "has_form": has_form,
        "has_script": has_script,
    }


def mask_sensitive_numbers(text: str) -> tuple[str, int]:
    """Mask bank account numbers, card numbers, and inline OTP/CVV/PIN codes before logging/storage."""
    if not text:
        return "", 0
    count = 0

    def _mask_card(match: re.Match[str]) -> str:
        nonlocal count
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        if len(digits) < 12:
            return raw
        count += 1
        last4 = digits[-4:]
        if "-" in raw:
            return f"XXXX-XXXX-XXXX-{last4}"
        if " " in raw:
            return f"XXXX XXXX XXXX {last4}"
        return f"XXXXXXXX{last4}"

    def _mask_context_acct(match: re.Match[str]) -> str:
        nonlocal count
        prefix, digits = match.group(1), match.group(2)
        if len(digits) <= 4:
            return match.group(0)
        count += 1
        return f"{prefix}{'X' * (len(digits) - 4)}{digits[-4:]}"

    def _mask_long_num(match: re.Match[str]) -> str:
        nonlocal count
        digits = match.group(0)
        count += 1
        return f"{'X' * (len(digits) - 4)}{digits[-4:]}"

    def _mask_secret(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return f"{match.group(1)}[MASKED]"

    masked = _CARD_RE.sub(_mask_card, text)
    masked = _CONTEXT_ACCT_RE.sub(_mask_context_acct, masked)
    masked = _STANDALONE_LONG_NUM_RE.sub(_mask_long_num, masked)
    masked = _OTP_VALUE_RE.sub(_mask_secret, masked)
    return masked, count


def match_bank_keywords(subject: str, text: str) -> list[str]:
    """Return unique banking/transaction keywords matched in subject + body."""
    combined = f"{subject}\n{text}"
    lower = combined.lower()
    matched: list[str] = []

    for kw, pat in _WORD_PATTERNS:
        if pat.search(combined) and kw not in matched:
            matched.append(kw)
    for phrase in BANK_PHRASE_KEYWORDS:
        if phrase in lower and phrase not in matched:
            matched.append(phrase)
    return matched


def filter_and_preprocess(subject: str, body_text: str, body_html: str = "") -> FilteredEmailContent:
    """Clean HTML, strip zero-width chars, mask account numbers, and check bank keywords."""
    raw_zw_total = 0

    clean_subject, zw_subj = strip_zero_width(subject or "")
    raw_zw_total += zw_subj

    html_info = inspect_and_clean_html(body_html) if body_html else {
        "text": "",
        "hidden_flags": [],
        "anchor_links": [],
        "has_form": False,
        "has_script": False,
    }

    # Prefer plain text when substantial; merge HTML text when plain is missing or shorter
    plain_raw = body_text or ""
    if body_html:
        _, zw_raw_html = strip_zero_width(body_html)
        _, zw_decoded_html = strip_zero_width(html_info["text"])
        raw_zw_total += max(zw_raw_html, zw_decoded_html)
        # If plain text is empty or dramatically shorter, use cleaned HTML text
        if not plain_raw.strip() or len(html_info["text"]) > len(plain_raw.strip()) * 1.15:
            base_text = html_info["text"]
        else:
            base_text = plain_raw
    else:
        # Handle inline HTML fragments pasted into raw text box
        if re.search(r"<\s*(?:html|body|div|p|a|table|span|script|style)\b", plain_raw, re.IGNORECASE):
            inline_info = inspect_and_clean_html(plain_raw)
            html_info["hidden_flags"].extend(
                f for f in inline_info["hidden_flags"] if f not in html_info["hidden_flags"]
            )
            html_info["anchor_links"].extend(inline_info["anchor_links"])
            html_info["has_form"] = html_info["has_form"] or inline_info["has_form"]
            html_info["has_script"] = html_info["has_script"] or inline_info["has_script"]
            base_text = inline_info["text"]
        else:
            base_text = plain_raw

    cleaned_body, zw_body = strip_zero_width(base_text)
    if not body_html:
        raw_zw_total += zw_body
    # Normalize excess blank lines while preserving readable structure
    cleaned_body = re.sub(r"\r\n?", "\n", cleaned_body)
    cleaned_body = re.sub(r"\n{3,}", "\n\n", cleaned_body).strip()

    matched_keywords = match_bank_keywords(clean_subject, cleaned_body)
    is_bank = len(matched_keywords) >= 1

    masked_text, masked_count = mask_sensitive_numbers(cleaned_body)

    return FilteredEmailContent(
        is_bank_email=is_bank,
        matched_keywords=matched_keywords,
        cleaned_text=cleaned_body,
        masked_text=masked_text,
        zero_width_count=raw_zw_total,
        hidden_html_flags=html_info["hidden_flags"],
        anchor_links=html_info["anchor_links"],
        has_html_form=bool(html_info["has_form"]),
        has_html_script=bool(html_info["has_script"]),
        masked_items_count=masked_count,
    )
