"""Fast-path sufficiency: the single-pass OCR gate.

A fast-path result ships only when the money reconciles AND a total is present.
Anything less must escalate to the full OCR pool - that is what keeps accuracy
on hard receipts identical to the pre-fast-path pipeline.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image

from app.core import pipeline
from app.core.extraction import Extraction, fast_path_sufficient
from app.core.ocr_engine import OcrBundle, OcrReading, Word
from app.core.reconcile import MoneyResult


def _extraction_with(money: MoneyResult | None, total: float | None) -> Extraction:
    extraction = Extraction()
    extraction.money = money
    if total is not None:
        extraction.fields["total_amount"] = total
    return extraction


def test_reconciled_with_total_ships():
    money = MoneyResult(reconciled=True)
    assert fast_path_sufficient(_extraction_with(money, 32.50)) is True


def test_reconciled_without_total_escalates():
    money = MoneyResult(reconciled=True)
    assert fast_path_sufficient(_extraction_with(money, None)) is False


def test_unreconciled_escalates_even_with_total():
    money = MoneyResult(reconciled=False)
    assert fast_path_sufficient(_extraction_with(money, 32.50)) is False


def test_no_money_escalates():
    assert fast_path_sufficient(_extraction_with(None, 32.50)) is False


def test_empty_extraction_escalates():
    assert fast_path_sufficient(_extraction_with(None, None)) is False


def _reading_from_lines(lines_of_text: list[str], variant: str = "paddle") -> OcrReading:
    words: list[Word] = []
    lines: list[list[Word]] = []
    for idx, line_str in enumerate(lines_of_text, start=1):
        line_words: list[Word] = []
        for token_idx, token in enumerate(line_str.split()):
            w = Word(
                text=token,
                confidence=0.95,
                left=10 + token_idx * 30,
                top=idx * 20,
                width=25,
                height=15,
                block=1,
                par=1,
                line=idx,
            )
            line_words.append(w)
            words.append(w)
        lines.append(line_words)
    return OcrReading(
        text="\n".join(lines_of_text),
        words=words,
        confidence=0.95,
        variant=variant,
        psm=0,
        engine="paddle",
        lines=lines,
    )


@pytest.mark.asyncio
async def test_fast_path_triggers_header_recovery_only_on_invoice_hint():
    img = Image.new("RGB", (200, 400))

    # Case 1: header title 'OFFICIAL RECEIPT' present and invoice_number missing -> triggers recovery
    primary_with_hint = _reading_from_lines([
        "ACME STORE CORP",
        "123 Ayala Ave, Makati",
        "OFFICIAL RECEIPT",
        "Date: 2026-05-07",
        "VATable Sales: 100.00",
        "VAT Amount: 12.00",
        "Total: 112.00",
    ])
    bundle_hint = OcrBundle(
        primary=primary_with_hint,
        supporting=[],
        all_readings=[primary_with_hint],
        early_exit=True,
    )
    recovered = _reading_from_lines(["OFFICIAL RECEIPT", "No, 0012345"], variant="region_paddle")
    mock_recovery = MagicMock(return_value=[recovered])

    with (
        patch("app.core.pipeline.read_pooled", new=AsyncMock(return_value=bundle_hint)),
        patch("app.core.pipeline.read_region_recovery", mock_recovery),
        patch("app.core.pipeline.normalize_extraction", new=AsyncMock()),
    ):
        _, extraction, _ = await pipeline._read_and_extract(
            [img], caller_country="PH", caller_location="Makati"
        )

    mock_recovery.assert_called_once_with(img, 0.0, 0.30, "eng")
    assert extraction.fields["invoice_number"] == "0012345"

    # Case 2: only BIR 5-year footer disclaimer -> no hint, no extra recovery call
    primary_no_hint = _reading_from_lines([
        "ACME STORE CORP",
        "123 Ayala Ave, Makati",
        "Date: 2026-05-07",
        "Item A 100.00",
        "VATable Sales: 100.00",
        "VAT Amount: 12.00",
        "Total: 112.00",
        "THIS INVOICE SHALL BE VALID FOR FIVE (5) YEARS",
    ])
    bundle_no_hint = OcrBundle(
        primary=primary_no_hint,
        supporting=[],
        all_readings=[primary_no_hint],
        early_exit=True,
    )
    mock_no_recovery = MagicMock(return_value=[])

    with (
        patch("app.core.pipeline.read_pooled", new=AsyncMock(return_value=bundle_no_hint)),
        patch("app.core.pipeline.read_region_recovery", mock_no_recovery),
        patch("app.core.pipeline.normalize_extraction", new=AsyncMock()),
    ):
        _, extraction2, _ = await pipeline._read_and_extract(
            [img], caller_country="PH", caller_location="Makati"
        )

    mock_no_recovery.assert_not_called()
    assert extraction2.fields["invoice_number"] is None
