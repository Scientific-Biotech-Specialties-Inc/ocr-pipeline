"""Async payout-proof pipeline: download -> quality -> OCR -> extract -> callback.

Separate from the receipt pipeline on purpose: payout proofs carry none of
the receipt completeness requirements (vendor, items, reconciliation).
Quality failures surface as async ``rejected`` callbacks, never sync 422.
"""

from __future__ import annotations

import asyncio
import logging

from app.config import settings
from app.core.callback import send_callback
from app.core.image_quality import check_image_quality, select_quality_failure
from app.core.ocr_engine import OcrReading, ocr_executor, read_segment_fast
from app.core.payout_proof import (
    PayoutExtraction,
    build_payout_callback_payload,
    extract_payout_fields,
)
from app.core.pipeline import download_file, load_images
from app.core.segment_merger import merge_segment_readings, split_tall_image_into_strips
from app.db.mongodb import MongoDBClient

logger = logging.getLogger(__name__)


async def _send(proof_id: int, callback_url: str | None, payload: dict) -> None:
    if callback_url:
        await send_callback(callback_url, payload)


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
            await MongoDBClient.update_job_status(job_id, "rejected")
            await _send(proof_id, callback_url, payload)
            logger.warning(
                "Payout proof %s rejected pre-OCR (code=%s)", proof_id, payload["rejection_code"]
            )
            return

        loop = asyncio.get_running_loop()
        readings: list[OcrReading] = []

        if len(images) == 1 and settings.ocr_virtual_tiling:
            strips = split_tall_image_into_strips(images[0])
            if len(strips) > 1:
                results = await asyncio.gather(
                    *(loop.run_in_executor(ocr_executor, read_segment_fast, strip, "eng") for strip in strips),
                    return_exceptions=True,
                )
                segments = [
                    (strip, res)
                    for strip, res in zip(strips, results)
                    if not isinstance(res, Exception)
                ]
                if segments:
                    merged, _gap = merge_segment_readings(segments)
                    readings = [merged]

        if not readings:
            results = await asyncio.gather(
                *(loop.run_in_executor(ocr_executor, read_segment_fast, img, "eng") for img in images),
                return_exceptions=True,
            )
            readings = [res for res in results if not isinstance(res, Exception)]

        if not readings:
            payload = {
                "proof_id": proof_id,
                "status": "failed",
                "error": "OCR produced no readable text from the payout proof image.",
            }
            await MongoDBClient.update_job_status(job_id, "failed")
            await _send(proof_id, callback_url, payload)
            return

        extraction = extract_payout_fields(readings)
        payload = build_payout_callback_payload(proof_id, extraction)
        await MongoDBClient.update_job_status(
            job_id, "completed" if payload["status"] == "completed" else "rejected"
        )
        await _send(proof_id, callback_url, payload)
        logger.info(
            "Payout proof %s callback sent (status=%s)", proof_id, payload["status"]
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
