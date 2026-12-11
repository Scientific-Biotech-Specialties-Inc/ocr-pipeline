"""Payout-proof mode: transfer-field extraction, callback contract, routing.

Synthetic fixtures only — modeled on real bank/e-wallet screenshot layouts
but with invented names and account numbers. No real PII is committed.
"""

from io import BytesIO
from unittest.mock import AsyncMock, patch

import pytest
from PIL import Image
from pydantic import ValidationError

from app.api.schemas.ocr import OcrProcessRequest
from app.core.ocr_engine import OcrReading, Word, group_lines
from app.core.payout_proof import (
    build_payout_callback_payload,
    extract_payout_fields,
)


def _reading(lines_text: list[str], confidence: float = 0.95) -> OcrReading:
    words: list[Word] = []
    for line_idx, line in enumerate(lines_text):
        x = 0
        for token in line.split():
            words.append(
                Word(
                    text=token,
                    confidence=confidence,
                    left=x,
                    top=line_idx * 24,
                    width=max(len(token) * 8, 8),
                    height=12,
                    block=1,
                    par=1,
                    line=line_idx + 1,
                )
            )
            x += len(token) * 8 + 8
    lines = group_lines(words)
    return OcrReading(
        text="\n".join(lines_text),
        words=words,
        confidence=confidence,
        variant="test",
        psm=6,
        engine="tesseract",
        lines=lines,
    )


UNIONBANK_LINES = [
    "Reference Number UB9999999 Transaction Date Dec 01, 2026 08:39 PM",
    "Description ONLINE FUND TRANSFER",
    "From Account",
    "MARIA CLARA REYES",
    "Personal Savings **** **** 9999",
    "To Account",
    "M*****A C****A R****S",
    "1234 5678 9012",
    "Amount PHP 3,200.00",
    "Thank you for using FakeBank Online",
]

GCASH_LINES = [
    "You have sent money to",
    "ANA MARIE LIM",
    "0917 123 4567",
    "Amount ₱1,500.00",
    "Fee ₱25.00",
    "Ref No. 7777777777777",
    "Date Nov 20, 2026 10:15 AM",
    "Available Balance ₱9,999.00",
]

INLINE_LINES = [
    "Transaction Date: 11/30/2026 02:15 PM",
    "Amount PHP 5,000.00",
    "Reference Number: 000123456",
    "Recipient: PEDRO SANTOS",
    "Account Number: 0012345678901",
]


def test_unionbank_style_screenshot_extracts_all_transfer_fields():
    result = extract_payout_fields([_reading(UNIONBANK_LINES)])

    assert result.amount == 3200.00
    assert result.transfer_fee is None
    assert result.transfer_date == "2026-12-01 20:39:00"
    assert result.reference_number == "UB9999999"
    assert result.recipient_name == "M*****A C****A R****S"
    assert result.account_last4 == "9012"
    assert result.confidence == pytest.approx(0.95)

    boxes = result.redaction_boxes.get("source_account", [])
    assert boxes, "expected source_account redaction boxes from the From section"
    box_tops = {box["y"] for box in boxes}
    # From-section value lines are indices 3 (name, y=72) and 4 (masked acct, y=96).
    assert 72 in box_tops
    assert 96 in box_tops
    # The recipient account line (index 7, y=168) must not be boxed for redaction.
    assert 168 not in box_tops
    assert "source_balance" not in result.redaction_boxes


PADDLE_STYLE_LINES = [
    "Transaction   Date",
    "Reference   Number",
    "Dec   01 ,  2026   08 : 39   PM",
    "UB9999999",
    "Description ONLINE   FUND   TRANSFER",
    "From   Account MARIA   CLARA",
    "REYES",
    "Personal   Savings",
    "9999",
    "**** ****",
    "M ***** A   C **** A   R **** S",
    "To   Account",
    "1234   5678   9012",
    "Amount PHP   3 ,  200.00",
    "Thank   you   for   using   FakeBank   Online",
]


def test_paddle_style_spaced_ocr_extracts_all_fields():
    result = extract_payout_fields([_reading(PADDLE_STYLE_LINES)])

    assert result.amount == 3200.00
    assert result.transfer_date == "2026-12-01 20:39:00"
    assert result.reference_number == "UB9999999"
    assert result.recipient_name == "M ***** A C **** A R **** S"
    assert result.account_last4 == "9012"
    # Source boxes must not cover the recipient account line (index 12, y=288).
    box_tops = {box["y"] for box in result.redaction_boxes.get("source_account", [])}
    assert 288 not in box_tops


PADDLE_ORDER_LINES = [
    "Reference   Number",
    "Dec   10 ,  2026   12 : 45   AM",
    "UBTEST101226",
    "ONLINE   FUND   TRANSFER",
    "Description",
    "From   Account",
    "SBSI   TEST   ACCOUNT",
    "Personal   Savings",
    "8144",
    "**** ****",
    "JANE   DOE",
    "To   Account",
    "1234   5678   3304",
    "PHP   3 ,  200.00",
    "Amount",
]


def test_paddle_reading_order_recipient_before_label_and_amount_value_first():
    result = extract_payout_fields([_reading(PADDLE_ORDER_LINES)])

    assert result.amount == 3200.00
    assert result.transfer_date == "2026-12-10 00:45:00"
    assert result.reference_number == "UBTEST101226"
    assert result.recipient_name == "JANE DOE"
    assert result.account_last4 == "3304"


def test_gcash_style_extracts_amount_fee_reference_and_skips_balance():
    result = extract_payout_fields([_reading(GCASH_LINES)])

    assert result.amount == 1500.00
    assert result.transfer_fee == 25.00
    assert result.transfer_date == "2026-11-20 10:15:00"
    assert result.reference_number == "7777777777777"
    assert result.recipient_name == "ANA MARIE LIM"
    assert result.account_last4 == "4567"


GCASH_EXPRESS_LINES = [
    "11:13",
    "Express Send",
    "AN••••A L.",
    "+63 917 123 4567",
    "Sent via GCash",
    "Amount 150.00",
    "Total Amount Sent ₱150.00",
    "Ref No. 7777777777777 Dec 11, 2026 11:13 PM",
    "By going digital, you reduce your carbon footprint",
]


def test_gcash_express_send_without_recipient_label_extracts_spaced_mobile_last4():
    result = extract_payout_fields([_reading(GCASH_EXPRESS_LINES)])

    assert result.amount == 150.00
    assert result.reference_number == "7777777777777"
    assert result.recipient_name == "AN••••A L."
    assert result.account_last4 == "4567"


def test_sender_mobile_in_from_section_is_not_taken_as_recipient_last4():
    result = extract_payout_fields(
        [
            _reading(
                [
                    "From Account",
                    "0917 123 9999",
                    "Amount PHP 150.00",
                    "Reference Number: ABC123456",
                ]
            )
        ]
    )

    assert result.account_last4 is None


def test_inline_label_layout_extracts_slash_date_recipient_and_last4():
    result = extract_payout_fields([_reading(INLINE_LINES)])

    assert result.amount == 5000.00
    assert result.transfer_date == "2026-11-30 14:15:00"
    assert result.reference_number == "000123456"
    assert result.recipient_name == "PEDRO SANTOS"
    assert result.account_last4 == "8901"


def test_completed_payload_matches_serms_callback_contract():
    extraction = extract_payout_fields([_reading(UNIONBANK_LINES)])
    payload = build_payout_callback_payload(77, extraction)

    assert payload["proof_id"] == 77
    assert payload["status"] == "completed"
    assert payload["amount"] == 3200.00
    assert payload["reference_number"] == "UB9999999"
    assert payload["transfer_date"] == "2026-12-01 20:39:00"
    assert payload["recipient_name"] == "M*****A C****A R****S"
    assert payload["account_last4"] == "9012"
    assert 0.0 <= payload["confidence"] <= 1.0
    assert payload["redaction_boxes"]["source_account"]


def test_missing_amount_rejects_with_named_reason():
    extraction = extract_payout_fields(
        [_reading(["Reference Number: ABC123456", "Date Nov 20, 2026 10:15 AM"])]
    )
    payload = build_payout_callback_payload(78, extraction)

    assert payload["status"] == "rejected"
    assert payload["rejection_code"] == "unreadable"
    assert "Amount" in payload["rejection_reason"]


def test_missing_reference_rejects_with_named_reason():
    extraction = extract_payout_fields([_reading(["Amount PHP 100.00", "Date Nov 20, 2026"])])
    payload = build_payout_callback_payload(79, extraction)

    assert payload["status"] == "rejected"
    assert payload["rejection_code"] == "unreadable"
    assert "Reference" in payload["rejection_reason"]


def test_schema_accepts_payout_proof_mode_fields():
    request = OcrProcessRequest(
        receipt_id=7,
        proof_id=7,
        mode="payout_proof",
        file_urls=["https://example.com/proof.jpg"],
        callback_url="https://serms.example.com/callback",
        prompt_instruction="Extract payout proof fields",
    )

    assert request.mode == "payout_proof"
    assert request.proof_id == 7


def test_schema_rejects_unknown_mode():
    with pytest.raises(ValidationError):
        OcrProcessRequest(
            receipt_id=7,
            mode="bogus",
            file_urls=["https://example.com/proof.jpg"],
            callback_url="https://serms.example.com/callback",
        )


def _tiny_png_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (10, 10), "white").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.asyncio
async def test_payout_mode_route_does_not_sync_reject_on_quality_failure():
    from httpx import ASGITransport, AsyncClient

    from app.config import settings
    from app.db.mongodb import MongoDBClient
    from app.main import app

    captured: dict = {}

    def fake_delay(*args, **kwargs):
        captured.update(kwargs)
        captured["_args"] = args

    mock_download = AsyncMock(return_value=_tiny_png_bytes())
    with (
        patch("app.api.routes.ocr._download_file", mock_download),
        patch.object(MongoDBClient, "create_job", new_callable=AsyncMock),
        patch("app.api.routes.ocr.process_receipt_task") as mock_task,
    ):
        mock_task.delay.side_effect = fake_delay
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            res = await client.post(
                "/api/ocr/process",
                headers={"Authorization": f"Bearer {settings.serms_api_key}"},
                json={
                    "receipt_id": 77,
                    "proof_id": 77,
                    "mode": "payout_proof",
                    "file_urls": ["https://example.com/proof.jpg"],
                    "callback_url": "https://serms.example.com/callback",
                },
            )

    assert res.status_code == 202
    # Payout dispatch must return fast (SERMS timeout is 10s): no download/quality in route.
    mock_download.assert_not_called()
    assert captured.get("mode") == "payout_proof"
    assert captured.get("proof_id") == 77


@pytest.mark.asyncio
async def test_receipt_mode_route_still_sync_rejects_tiny_image():
    from httpx import ASGITransport, AsyncClient

    from app.config import settings
    from app.db.mongodb import MongoDBClient
    from app.main import app

    with (
        patch("app.api.routes.ocr._download_file", new=AsyncMock(return_value=_tiny_png_bytes())),
        patch.object(MongoDBClient, "create_job", new_callable=AsyncMock),
        patch("app.api.routes.ocr.process_receipt_task"),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            res = await client.post(
                "/api/ocr/process",
                headers={"Authorization": f"Bearer {settings.serms_api_key}"},
                json={
                    "receipt_id": 5,
                    "file_urls": ["https://example.com/receipt.png"],
                    "callback_url": "https://serms.example.com/callback",
                },
            )

    assert res.status_code == 422


@pytest.mark.asyncio
async def test_payout_pipeline_sends_completed_callback(monkeypatch):
    import app.core.payout_pipeline as payout_pipeline
    from app.core.image_quality import QualityCheckResult
    from app.db.mongodb import MongoDBClient

    sent: list[dict] = []

    async def fake_send_callback(url, payload):
        sent.append(payload)
        return True, None

    monkeypatch.setattr(payout_pipeline, "download_file", AsyncMock(return_value=b"img"))
    monkeypatch.setattr(
        payout_pipeline,
        "load_images",
        lambda data, url: [Image.new("RGB", (800, 400), "white")],
    )
    monkeypatch.setattr(
        payout_pipeline,
        "check_image_quality",
        lambda img: QualityCheckResult(passed=True),
    )
    monkeypatch.setattr(
        payout_pipeline,
        "read_fast",
        lambda img, lang="eng": _reading(UNIONBANK_LINES),
    )
    monkeypatch.setattr(
        payout_pipeline,
        "read_segment_fast",
        lambda img, lang="eng": _reading(UNIONBANK_LINES),
    )
    monkeypatch.setattr(payout_pipeline, "send_callback_with_response", fake_send_callback)
    monkeypatch.setattr(MongoDBClient, "update_job_status", AsyncMock())

    await payout_pipeline.process_payout_proof(
        job_id="job-1",
        proof_id=77,
        file_url="https://example.com/proof.jpg",
        callback_url="https://serms.example.com/callback",
        source_service="serms",
        file_urls=None,
    )

    assert sent and sent[0]["status"] == "completed"
    assert sent[0]["amount"] == 3200.00
    assert sent[0]["reference_number"] == "UB9999999"


@pytest.mark.asyncio
async def test_payout_pipeline_sends_rejected_callback_when_amount_missing(monkeypatch):
    import app.core.payout_pipeline as payout_pipeline
    from app.core.image_quality import QualityCheckResult
    from app.db.mongodb import MongoDBClient

    sent: list[dict] = []

    async def fake_send_callback(url, payload):
        sent.append(payload)
        return True, None

    monkeypatch.setattr(payout_pipeline, "download_file", AsyncMock(return_value=b"img"))
    monkeypatch.setattr(
        payout_pipeline,
        "load_images",
        lambda data, url: [Image.new("RGB", (800, 400), "white")],
    )
    monkeypatch.setattr(
        payout_pipeline,
        "check_image_quality",
        lambda img: QualityCheckResult(passed=True),
    )
    monkeypatch.setattr(
        payout_pipeline,
        "read_fast",
        lambda img, lang="eng": _reading(["Reference Number: ABC123456"]),
    )
    monkeypatch.setattr(
        payout_pipeline,
        "read_segment_fast",
        lambda img, lang="eng": _reading(["Reference Number: ABC123456"]),
    )
    monkeypatch.setattr(payout_pipeline, "send_callback_with_response", fake_send_callback)
    monkeypatch.setattr(MongoDBClient, "update_job_status", AsyncMock())

    await payout_pipeline.process_payout_proof(
        job_id="job-2",
        proof_id=78,
        file_url="https://example.com/proof.jpg",
        callback_url="https://serms.example.com/callback",
        source_service="serms",
        file_urls=None,
    )

    assert sent and sent[0]["status"] == "rejected"
    assert "Amount" in sent[0]["rejection_reason"]


@pytest.mark.asyncio
async def test_payout_pipeline_retries_failed_callback(monkeypatch):
    import app.core.payout_pipeline as payout_pipeline
    from app.core.image_quality import QualityCheckResult
    from app.db.mongodb import MongoDBClient

    attempts: list[dict] = []
    outcomes = iter([(False, None), (False, None), (True, None)])

    async def flaky_send(url, payload):
        attempts.append(payload)
        return next(outcomes)

    monkeypatch.setattr(payout_pipeline.settings, "callback_max_retries", 3)
    monkeypatch.setattr(payout_pipeline.settings, "callback_backoff_seconds", "0,0")
    monkeypatch.setattr(payout_pipeline, "download_file", AsyncMock(return_value=b"img"))
    monkeypatch.setattr(
        payout_pipeline,
        "load_images",
        lambda data, url: [Image.new("RGB", (800, 400), "white")],
    )
    monkeypatch.setattr(
        payout_pipeline,
        "check_image_quality",
        lambda img: QualityCheckResult(passed=True),
    )
    monkeypatch.setattr(
        payout_pipeline,
        "read_fast",
        lambda img, lang="eng": _reading(UNIONBANK_LINES),
    )
    monkeypatch.setattr(
        payout_pipeline,
        "read_segment_fast",
        lambda img, lang="eng": _reading(UNIONBANK_LINES),
    )
    monkeypatch.setattr(payout_pipeline, "send_callback_with_response", flaky_send)
    monkeypatch.setattr(MongoDBClient, "update_job_status", AsyncMock())

    await payout_pipeline.process_payout_proof(
        job_id="job-3",
        proof_id=80,
        file_url="https://example.com/proof.jpg",
        callback_url="https://serms.example.com/callback",
        source_service="serms",
        file_urls=None,
    )

    assert len(attempts) == 3
    assert attempts[-1]["status"] == "completed"
