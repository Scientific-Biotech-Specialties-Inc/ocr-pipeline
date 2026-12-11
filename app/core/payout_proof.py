"""Deterministic transfer-field extraction for payout proofs.

Payout mode (``mode='payout_proof'``) is intentionally separate from the
receipt pipeline: a bank/e-wallet transfer screenshot has no vendor header,
line items, or VAT blocks, so receipt completeness gates must not apply.

Extraction mirrors the label-anchor patterns SERMS already uses for native
PDF proofs (``PdfTextExtractor``) plus section-aware handling for app
screenshots (label line followed by value lines). Every critical field is
derived from — and grounded in — OCR text; no LLM is involved.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Sequence

from app.core.ocr_engine import OcrReading, Word, group_lines

MONEY_RE = r"([0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]{1,2})?|[0-9]+(?:\.[0-9]{1,2})?)"
AMOUNT_LABEL_RE = re.compile(
    r"\b(?:Transfer\s+Amount|Amount\s+(?:Sent|Transferred|Paid|Credited)|Net\s+Amount|Amount)\b"
    r"\s*[:\-]?\s*(?:PHP|Php|PhP|₱|P)?\s*" + MONEY_RE,
    re.IGNORECASE,
)
TOTAL_LABEL_RE = re.compile(
    r"\bTotal(?:\s+Amount)?\b\s*[:\-]?\s*(?:PHP|Php|PhP|₱|P)?\s*" + MONEY_RE,
    re.IGNORECASE,
)
CURRENCY_MONEY_RE = re.compile(
    r"(?:PHP|Php|PhP|₱)\s*([0-9]{1,3}(?:,[0-9]{3})*\.[0-9]{2})",
    re.IGNORECASE,
)
FEE_RE = re.compile(
    r"\b(?:Transfer|Convenience|Service|Transaction|InstaPay|PESONet|Bank)?\s*Fee\b"
    r"\s*[:\-]?\s*(?:PHP|Php|PhP|₱|P)?\s*" + MONEY_RE,
    re.IGNORECASE,
)
FEE_FREE_RE = re.compile(
    r"\b(?:Transfer|Convenience|Service|Transaction|InstaPay|PESONet|Bank)?\s*Fee\b\s*[:\-]?\s*(?:Free|Waived)\b",
    re.IGNORECASE,
)
EXCLUDED_MONEY_LINE_RE = re.compile(r"\b(?:Fee|Charge|Balance)\b", re.IGNORECASE)

_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)"
_TIME_TAIL = r"(?:\s+(?:at\s+)?\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?)?"
DATE_PATTERNS = [
    re.compile(r"\b(\d{4}[-/]\d{2}[-/]\d{2}(?:\s+\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?)?)\b", re.IGNORECASE),
    re.compile(r"\b(" + _MONTH + r"[a-z]*\.?\s+\d{1,2},?\s+\d{4}" + _TIME_TAIL + r")\b", re.IGNORECASE),
    re.compile(r"\b(\d{1,2}\s+" + _MONTH + r"[a-z]*\.?\s+\d{4}" + _TIME_TAIL + r")\b", re.IGNORECASE),
    re.compile(r"\b(\d{1,2}[-/]\d{1,2}[-/]\d{4}" + _TIME_TAIL + r")\b", re.IGNORECASE),
]
DATE_PRIMARY_LABEL_RE = re.compile(
    r"\b(?:Transfer\s+Date|Transaction\s+Date|Value\s+Date|Posting\s+Date|Date\s*&\s*Time|Timestamp|Processed\s+On)\b",
    re.IGNORECASE,
)
DATE_GENERIC_LABEL_RE = re.compile(r"\b(?:Created\s+On|Date)\b", re.IGNORECASE)
DATE_EXCLUDED_LABEL_RE = re.compile(r"\b(?:Printed|Generated|Exported)\s+Date\b", re.IGNORECASE)

REFERENCE_RE = re.compile(
    r"\b(?:Reference\s*(?:No\.?|Number|#)|Ref\.?\s*(?:No\.?|Number|#)|Ref(?=\s*[:#])"
    r"|Trace\s*(?:No\.?|Number)|Transaction\s*(?:ID|No\.?|Ref)|Confirmation\s*(?:No\.?|Number))"
    r"\s*[:\-#]*\s*([A-Z0-9][A-Z0-9\-_]{4,60})",
    re.IGNORECASE,
)
REFERENCE_LABEL_ONLY_RE = re.compile(
    r"\b(?:Reference\s*(?:No\.?|Number|#)?|Ref\.?\s*(?:No\.?|Number|#)?|Transaction\s*(?:ID|No\.?|Ref))\s*[:\-#]*$",
    re.IGNORECASE,
)

RECIPIENT_SECTION_RE = re.compile(
    r"^\s*(?:You\s+have\s+sent\s+money\s+to|Sent\s+money\s+to|To\s+Account|Recipient(?:\s+Name)?"
    r"|Beneficiary(?:\s+Name)?|Account\s+Name|Receiver(?:\s+Name)?|Sent\s+To|Paid\s+To|Destination|To)"
    r"\b\s*[:\-]?\s*(.*)$",
    re.IGNORECASE,
)
FROM_SECTION_RE = re.compile(
    r"^\s*(?:From\s+Account|Source\s+Account|Debit\s+Account|From|Sender)\b",
    re.IGNORECASE,
)
SECTION_STOP_RE = re.compile(
    r"^\s*(?:Amount|Fee|Charge|Reference|Ref\.?|Transaction\s+Date|Date\s*&\s*Time|Balance)\b",
    re.IGNORECASE,
)
SEPARATOR_RE = re.compile(r"^\s*[-_=]{3,}\s*$")
MASKED_LAST4_RE = re.compile(r"(?:\*{2,}|x{2,}|X{2,}|•{2,}|ending\s+in)[\-\s]*(\d{4})\b", re.IGNORECASE)
TRAILING_MASKED_ACCT_RE = re.compile(
    r"\s*(?:[\(\[]?\s*(?:\*{2,}|x{2,}|X{2,}|•{2,})[\-\s]*\d{4}\s*[\)\]]?|\-\s*(?:\*{2,}|x{2,}|X{2,}|•{2,})\d{4})\s*$",
    re.IGNORECASE,
)

_DATE_FORMATS = [
    "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d",
    "%Y-%m-%d %I:%M %p", "%Y-%m-%d %I:%M:%S %p",
    "%b %d, %Y %I:%M %p", "%b %d, %Y %I:%M:%S %p", "%b %d, %Y",
    "%B %d, %Y %I:%M %p", "%B %d, %Y %I:%M:%S %p", "%B %d, %Y",
    "%b %d %Y %I:%M %p", "%B %d %Y %I:%M %p",
    "%b %d, %Y %H:%M", "%B %d, %Y %H:%M",
    "%d %b %Y %I:%M %p", "%d %B %Y %I:%M %p", "%d %b %Y", "%d %B %Y",
]


@dataclass
class PayoutExtraction:
    amount: float | None = None
    transfer_fee: float | None = None
    transfer_date: str | None = None
    reference_number: str | None = None
    recipient_name: str | None = None
    account_last4: str | None = None
    confidence: float = 0.0
    redaction_boxes: dict[str, list[dict]] = field(default_factory=dict)


def _money(match_value: str) -> float:
    return round(float(match_value.replace(",", "")), 2)


def _normalize_money_spacing(value: str) -> str:
    """Collapse PaddleOCR's spaced punctuation inside money tokens (``3 , 200.00``)."""
    normalized = re.sub(r"\s+", " ", value)
    for _ in range(3):
        collapsed = re.sub(r"(\d)\s*,\s*(\d)", r"\1,\2", normalized)
        collapsed = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", collapsed)
        if collapsed == normalized:
            break
        normalized = collapsed
    return normalized


def _normalize_date_spacing(value: str) -> str:
    """Collapse OCR spacing around date punctuation (``Dec 01 , 2026 08 : 39``)."""
    normalized = re.sub(r"\s+", " ", value)
    normalized = re.sub(r"\s+,", ",", normalized)
    normalized = re.sub(r",\s*(\d)", r", \1", normalized)
    normalized = re.sub(r"(\d)\s*:\s*(\d)", r"\1:\2", normalized)
    return normalized


def _find_amount(lines: list[str], text: str) -> tuple[float | None, int | None]:
    lines = [_normalize_money_spacing(line) for line in lines]
    text = _normalize_money_spacing(text)
    for idx, line in enumerate(lines):
        if EXCLUDED_MONEY_LINE_RE.search(line):
            continue
        match = AMOUNT_LABEL_RE.search(line)
        if match:
            return _money(match.group(1)), idx
        if re.search(r"\b(?:Transfer\s+Amount|Amount)\b", line, re.IGNORECASE):
            # Value may sit on the next visual line when columns don't merge.
            for nxt in lines[idx + 1 : idx + 3]:
                if EXCLUDED_MONEY_LINE_RE.search(nxt):
                    continue
                money = CURRENCY_MONEY_RE.search(nxt) or re.search(
                    r"([0-9]{1,3}(?:,[0-9]{3})*\.[0-9]{2})", nxt
                )
                if money:
                    return _money(money.group(1)), idx + 1
    for idx, line in enumerate(lines):
        if EXCLUDED_MONEY_LINE_RE.search(line):
            continue
        match = TOTAL_LABEL_RE.search(line)
        if match:
            return _money(match.group(1)), idx
    for idx, line in enumerate(lines):
        if EXCLUDED_MONEY_LINE_RE.search(line):
            continue
        match = CURRENCY_MONEY_RE.search(line)
        if match:
            return _money(match.group(1)), idx
    match = AMOUNT_LABEL_RE.search(text)
    if match:
        return _money(match.group(1)), None
    return None, None


def _find_fee(lines: list[str], text: str) -> float | None:
    lines = [_normalize_money_spacing(line) for line in lines]
    text = _normalize_money_spacing(text)
    for line in lines:
        match = FEE_RE.search(line)
        if match:
            return _money(match.group(1))
        if FEE_FREE_RE.search(line):
            return 0.0
    match = FEE_RE.search(text)
    return _money(match.group(1)) if match else None


def _parse_date_raw(raw: str) -> str | None:
    normalized = re.sub(r"\bSept\b\.?", "Sep", raw, flags=re.IGNORECASE)
    normalized = re.sub(r"\s+at\s+", " ", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\s+", " ", normalized).strip(" ,")

    slash = re.match(r"^(\d{1,2})[-/](\d{1,2})[-/](\d{4})(.*)$", normalized)
    if slash:
        first, second, year, tail = int(slash.group(1)), int(slash.group(2)), slash.group(3), slash.group(4).strip()
        if first > 12:
            iso_date = f"{int(year):04d}-{second:02d}-{first:02d}"
        else:
            iso_date = f"{int(year):04d}-{first:02d}-{second:02d}"
        normalized = f"{iso_date} {tail}".strip()

    has_time = re.search(r"\d{1,2}:\d{2}", raw) is not None
    for fmt in _DATE_FORMATS:
        try:
            parsed = datetime.strptime(normalized, fmt)
        except ValueError:
            continue
        return parsed.strftime("%Y-%m-%d %H:%M:%S") if has_time else parsed.strftime("%Y-%m-%d")
    return None


def _match_date_patterns(subject: str) -> str | None:
    for pattern in DATE_PATTERNS:
        match = pattern.search(subject)
        if match:
            parsed = _parse_date_raw(match.group(1))
            if parsed is not None:
                return parsed
    return None


def _find_transfer_date(lines: list[str], text: str) -> str | None:
    lines = [_normalize_date_spacing(line) for line in lines]
    text = _normalize_date_spacing(text)
    for line in lines:
        if DATE_PRIMARY_LABEL_RE.search(line):
            parsed = _match_date_patterns(line)
            if parsed is not None:
                return parsed
    for line in lines:
        if DATE_EXCLUDED_LABEL_RE.search(line):
            continue
        if DATE_GENERIC_LABEL_RE.search(line):
            parsed = _match_date_patterns(line)
            if parsed is not None:
                return parsed
    return _match_date_patterns(text)


def _find_reference(lines: list[str], text: str) -> str | None:
    collapsed = re.sub(r"\s+", " ", text)
    pos = 0
    while pos < len(collapsed):
        match = REFERENCE_RE.search(collapsed, pos)
        if not match:
            break
        candidate = match.group(1).strip(" \t\r\n.,;:")
        if re.search(r"\d", candidate):
            return candidate
        # Label consumed the next field's label (two-column layouts): keep scanning.
        pos = match.start() + 1
    # Label-only line (two-column screenshots put values on the following lines,
    # possibly not immediately: the interleaved date value can sit in between).
    for idx, line in enumerate(lines):
        if REFERENCE_LABEL_ONLY_RE.search(line):
            for following in lines[idx + 1 : idx + 4]:
                for token_match in re.finditer(r"([A-Z0-9][A-Z0-9\-_]{5,60})", following, re.IGNORECASE):
                    candidate = token_match.group(1).strip(" \t\r\n.,;:")
                    if re.search(r"\d", candidate):
                        return candidate
    return None


def _clean_recipient_name(value: str) -> str:
    cleaned = TRAILING_MASKED_ACCT_RE.sub("", value.strip())
    return cleaned.strip(" \t\r\n-|")


def _digit_groups(text_value: str) -> list[str]:
    return re.findall(r"\d+", text_value)


_MOBILE_DIGITS_RE = re.compile(r"^(?:63|0)9\d{9}$")


def _standalone_mobile_last4(line: str) -> str | None:
    """Last 4 of a standalone PH mobile line (spaced/contiguous/dashed), else None."""
    stripped = line.strip()
    if not re.fullmatch(r"\+?[\d\s\-]+", stripped):
        return None
    joined = re.sub(r"\D", "", stripped)
    return joined[-4:] if _MOBILE_DIGITS_RE.fullmatch(joined) else None


def _find_recipient(
    lines: list[str],
) -> tuple[str | None, str | None]:
    """Section-aware recipient/last4 for screenshot layouts (label line, then values)."""
    for start, line in enumerate(lines):
        match = RECIPIENT_SECTION_RE.match(line)
        if not match:
            continue
        inline = (match.group(1) or "").strip()
        name: str | None = None
        last4: str | None = None
        masked_last4: str | None = None

        def scan_digits(candidate_text: str) -> None:
            nonlocal last4, masked_last4
            if last4:
                return
            groups = _digit_groups(candidate_text)
            joined = "".join(groups)
            if len(joined) >= 7:
                last4 = joined[-4:]
                return
            masked = MASKED_LAST4_RE.search(candidate_text)
            if masked and masked_last4 is None:
                masked_last4 = masked.group(1)

        if inline:
            scan_digits(inline)
            if re.search(r"[A-Za-z]", inline) and len(_digit_groups(inline)) == 0:
                name = _clean_recipient_name(inline)
            elif re.search(r"[A-Za-z]", inline) and len("".join(_digit_groups(inline))) < 7:
                name = _clean_recipient_name(inline)

        for following in lines[start + 1 : start + 5]:
            if SEPARATOR_RE.match(following) or SECTION_STOP_RE.match(following):
                break
            if FROM_SECTION_RE.match(following):
                break
            scan_digits(following)
            # Some engines emit the amount value before its label; a money line
            # is never the recipient name (the before-label fallback handles those).
            normalized_following = _normalize_money_spacing(following)
            is_money_line = bool(
                CURRENCY_MONEY_RE.search(normalized_following)
                or AMOUNT_LABEL_RE.search(normalized_following)
            )
            if name is None and not is_money_line and re.search(r"[A-Za-z]", following):
                name = _clean_recipient_name(following)
            if name is not None and last4 is not None:
                break

        if name is None:
            # Some engines emit the recipient name line just before its label
            # (reading-order artifact); look back up to two lines.
            for previous in reversed(lines[max(0, start - 2) : start]):
                if SEPARATOR_RE.match(previous) or FROM_SECTION_RE.match(previous):
                    continue
                if SECTION_STOP_RE.match(previous):
                    continue
                if re.search(r"[A-Za-z]", previous):
                    name = _clean_recipient_name(previous)
                    break

        return name or None, last4 or masked_last4

    # Fallback: masked account ending outside any From/source section.
    masked_last4: str | None = None
    in_from_section = False
    for line in lines:
        if FROM_SECTION_RE.match(line):
            in_from_section = True
            continue
        if RECIPIENT_SECTION_RE.match(line):
            in_from_section = False
        if in_from_section:
            continue
        masked = MASKED_LAST4_RE.search(line)
        if masked:
            masked_last4 = masked.group(1)
            break
    if masked_last4:
        return None, masked_last4

    # Fallback: standalone local mobile number (GCash Express Send shows a
    # masked-name line, then a spaced "+63 ..." number, then "Sent via GCash"
    # — no recipient label and no masked ending). Only accept a strict
    # mobile-shaped line before any Amount/Fee/Reference/Date stop line,
    # outside a From section; the preceding letter line is the name.
    in_from_section = False
    previous_name_line: str | None = None
    for line in lines:
        if FROM_SECTION_RE.match(line):
            in_from_section = True
            continue
        if RECIPIENT_SECTION_RE.match(line):
            in_from_section = False
            continue
        if in_from_section:
            continue
        if SECTION_STOP_RE.match(line):
            break
        mobile_last4 = _standalone_mobile_last4(line)
        if mobile_last4:
            name = _clean_recipient_name(previous_name_line) if previous_name_line else None
            return (name or None, mobile_last4)
        if re.search(r"[A-Za-z]", line) and not re.search(r"\d{4,}", line):
            previous_name_line = line
    return None, None


def _word_box(words: Sequence[Word]) -> dict:
    return {
        "x": float(min(w.left for w in words)),
        "y": float(min(w.top for w in words)),
        "width": float(max(w.left + w.width for w in words) - min(w.left for w in words)),
        "height": float(max(w.top + w.height for w in words) - min(w.top for w in words)),
    }


def _find_source_boxes(lines_words: list[list[Word]], lines: list[str]) -> dict[str, list[dict]]:
    boxes: dict[str, list[dict]] = {}
    for start, line in enumerate(lines):
        if not FROM_SECTION_RE.match(line):
            continue
        for idx in range(start + 1, min(start + 5, len(lines))):
            following = lines[idx]
            if SEPARATOR_RE.match(following) or SECTION_STOP_RE.match(following):
                break
            if RECIPIENT_SECTION_RE.match(following):
                break
            # A masked alphabetic name (letter-attached asterisks) after source
            # lines belongs to the recipient section (some engines emit it
            # before the To label); standalone **** account tokens do not count.
            if boxes.get("source_account") and re.search(r"[A-Za-z]\*{2,}", following):
                break
            words = lines_words[idx] if idx < len(lines_words) else []
            if not words:
                continue
            field_name = "source_balance" if "balance" in following.lower() else "source_account"
            boxes.setdefault(field_name, []).append(_word_box(words))
        break
    return boxes


def _grounded_amount(amount: float, text: str) -> bool:
    needle = re.sub(r"\D", "", f"{amount:.2f}")
    haystack = re.sub(r"\D", "", text)
    return bool(needle) and needle in haystack


def extract_payout_fields(readings: Sequence[OcrReading]) -> PayoutExtraction:
    if not readings:
        return PayoutExtraction()

    primary = readings[0]
    lines_words: list[list[Word]] = list(primary.lines) if primary.lines else group_lines(primary.words)
    lines = [" ".join(w.text for w in line_words) for line_words in lines_words]
    if not lines:
        lines = [ln.strip() for ln in primary.text.splitlines() if ln.strip()]
        lines_words = [[] for _ in lines]
    text = "\n".join(reading.text for reading in readings if reading.text)

    amount, amount_line_idx = _find_amount(lines, text)
    if amount is not None and not _grounded_amount(amount, text):
        amount, amount_line_idx = None, None

    reference = _find_reference(lines, text)
    if reference is not None and reference not in text:
        reference = None

    recipient_name, account_last4 = _find_recipient(lines)

    confidence_words: list[Word] = []
    if amount_line_idx is not None and amount_line_idx < len(lines_words):
        confidence_words.extend(w for w in lines_words[amount_line_idx] if re.search(r"\d", w.text))
    if reference:
        for line_words in lines_words:
            if any(reference in w.text for w in line_words):
                confidence_words.extend(w for w in line_words if reference in w.text)
                break
    if confidence_words:
        confidence = round(sum(w.confidence for w in confidence_words) / len(confidence_words), 4)
    else:
        confidence = round(float(primary.confidence or 0.0), 4)
    confidence = max(0.0, min(float(confidence), 1.0))

    return PayoutExtraction(
        amount=amount,
        transfer_fee=_find_fee(lines, text),
        transfer_date=_find_transfer_date(lines, text),
        reference_number=reference,
        recipient_name=recipient_name,
        account_last4=account_last4,
        confidence=confidence,
        redaction_boxes=_find_source_boxes(lines_words, lines),
    )


def missing_critical_fields(extraction: PayoutExtraction) -> list[str]:
    missing: list[str] = []
    if extraction.amount is None:
        missing.append("Amount")
    if not extraction.reference_number:
        missing.append("Reference Number")
    return missing


def payout_rejection_reason(extraction: PayoutExtraction) -> str | None:
    missing = missing_critical_fields(extraction)
    if not missing:
        return None
    joined = " and ".join(missing)
    return (
        f"Payout proof unreadable: could not extract {joined} from the image. "
        "Please upload a clearer proof of payment."
    )


def build_payout_callback_payload(
    proof_id: int,
    extraction: PayoutExtraction,
    rejection_reason: str | None = None,
    rejection_code: str = "unreadable",
) -> dict:
    reason = rejection_reason if rejection_reason is not None else payout_rejection_reason(extraction)
    payload: dict = {
        "proof_id": proof_id,
        "status": "rejected" if reason else "completed",
        "amount": extraction.amount,
        "transfer_fee": extraction.transfer_fee,
        "transfer_date": extraction.transfer_date,
        "reference_number": extraction.reference_number,
        "recipient_name": extraction.recipient_name,
        "account_last4": extraction.account_last4,
        "confidence": extraction.confidence,
    }
    if reason:
        payload["rejection_code"] = rejection_code
        payload["rejection_reason"] = reason
        payload["error"] = reason
    if extraction.redaction_boxes:
        payload["redaction_boxes"] = extraction.redaction_boxes
    return payload
