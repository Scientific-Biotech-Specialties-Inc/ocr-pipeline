"""Async payout-proof pipeline: download -> quality -> OCR -> extract -> callback.

Separate from the receipt pipeline on purpose: payout proofs carry none of
the receipt completeness requirements (vendor, items, reconciliation).
Quality failures surface as async ``rejected`` callbacks, never sync 422.
"""

from __future__ import annotations

import asyncio
import logging
import time

from app.config import settings
from app.core.callback import send_callback_with_response
from app.core.image_quality import check_image_quality, select_quality_failure
from app.core.ocr_engine import OcrReading, ocr_executor, read_fast, read_segment_fast
from app.core.payout_proof import (
    PayoutExtraction,
    build_payout_callback_payload,
    extract_payout_fields,
)
from app.core.pipeline import download_file, load_images
from app.db.mongodb import MongoDBClient

logger = logging.getLogger(__name__)


def _callback_backoffs() -> list[float]:
    values: list[float] = []
    for part in str(settings.callback_backoff_seconds or "").split(","):
        try:
            values.append(float(part.strip()))
        except ValueError:
            continue
    return values or [10.0, 30.0]


async def _send(proof_id: int, callback_url: str | None, payload: dict) -> bool:
    """Deliver callback with bounded retries; return actual delivery result."""
    if not callback_url:
        return False
    attempts = max(1, int(settings.callback_max_retries or 1))
    backoffs = _callback_backoffs()
    for attempt in range(1, attempts + 1):
        ok, _body = await send_callback_with_response(callback_url, payload)
        if ok:
            if attempt > 1:
                logger.info(
                    "Payout proof %s callback delivered on attempt %d/%d",
                    proof_id, attempt, attempts,
                )
            return True
        if attempt < attempts:
            delay = backoffs[min(attempt - 1, len(backoffs) - 1)]
            logger.warning(
                "Payout proof %s callback attempt %d/%d failed; retrying in %.0fs",
                proof_id, attempt, attempts, delay,
            )
            await asyncio.sleep(delay)
    logger.error(
        "Payout proof %s callback failed after %d attempts (url=%s)",
        proof_id, attempts, callback_url,
    )
    return False


async def process_payout_proof(
    job_id: str,
    proof_id: int,
    file_url: str,
    callback_url: str,
    source_service: str,
    file_urls: list[str] | None = None,
) -> None:
    logger.info("Starting payout-proof pipeline for job %s (proof_id=%s)", job_id, proof_id)
    try:
        await MongoDBClient.update_job_status(job_id, "processing")

        primary_url = file_url or (file_urls[0] if file_urls else "")
        file_bytes = await download_file(primary_url)
        images = load_images(file_bytes, primary_url)
        if not images:
            raise ValueError("No images extracted from payout proof file")

        def _quality_failure():
            results = [check_image_quality(img) for img in images]
            if len(images) > 1 and any(res.passed for res in results):
                return None
            return select_quality_failure(results)

        quality_failure = await asyncio.to_thread(_quality_failure)
        if quality_failure is not None:
            reason = quality_failure.rejection_reason or "Payout proof image failed quality checks."
            payload = build_payout_callback_payload(
                proof_id,
                PayoutExtraction(),
                rejection_reason=reason,
                rejection_code=quality_failure.rejection_code or "quality_failed",
            )
            delivered = await _send(proof_id, callback_url, payload)
            await MongoDBClient.update_job_status(job_id, "rejected" if delivered else "failed")
            logger.warning(
                "Payout proof %s rejected pre-OCR (code=%s, delivered=%s)",
                proof_id, payload["rejection_code"], delivered,
            )
            return

        # Paddle primary + Tesseract corroboration: Tesseract's preprocessed
        # pass drops inverted (white-on-color) screenshot headers entirely,
        # while Paddle reads them; Tesseract body text in turn corroborates
        # amounts Paddle spaces out. Both are single passes — no tiling, no
        # pooled variant search — so this stays seconds-scale.
        loop = asyncio.get_running_loop()
        t_ocr = time.perf_counter()
        ocr_tasks = []
        for img in images:
            ocr_tasks.append(loop.run_in_executor(ocr_executor, read_segment_fast, img, "eng"))
            ocr_tasks.append(loop.run_in_executor(ocr_executor, read_fast, img, "eng"))
        results = await asyncio.gather(*ocr_tasks, return_exceptions=True)
        readings: list[OcrReading] = [
            res for res in results if not isinstance(res, Exception) and res.text.strip()
        ]
        logger.info(
            "Payout proof %s OCR done in %.1fs (%d readings)",
            proof_id, time.perf_counter() - t_ocr, len(readings),
        )

        if not readings:
            payload = {
                "proof_id": proof_id,
                "status": "failed",
                "error": "OCR produced no readable text from the payout proof image.",
            }
            await _send(proof_id, callback_url, payload)
            await MongoDBClient.update_job_status(job_id, "failed")
            return

        extraction = extract_payout_fields(readings)
        payload = build_payout_callback_payload(proof_id, extraction)
        delivered = await _send(proof_id, callback_url, payload)
        await MongoDBClient.update_job_status(
            job_id,
            ("completed" if payload["status"] == "completed" else "rejected") if delivered else "failed",
        )
        logger.info(
            "Payout proof %s processed (status=%s, callback_delivered=%s)",
            proof_id, payload["status"], delivered,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Payout proof pipeline failed for proof_id=%s", proof_id)
        try:
            await MongoDBClient.update_job_status(job_id, "failed")
            await _send(
                proof_id,
                callback_url,
                {
                    "proof_id": proof_id,
                    "status": "failed",
                    "error": f"Payout proof processing failed: {exc}",
                },
            )
        except Exception:  # noqa: BLE001
            logger.exception("Failed to send payout-proof failure callback for proof_id=%s", proof_id)
