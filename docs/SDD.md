# System Design Document (SDD): OCR Pipeline

## 1. System Components & Subsystems
The OCR Pipeline is structured into three primary subsystems that handle requests, manage background workers, and store data asynchronously.

```
+--------------------------------------------------------+
|                      OCR Pipeline                      |
+------------------+------------------+------------------+
|   1. API Layer   |   2. Task Queue  |  3. Data Layer   |
|     FastAPI      |   Celery Workers | MongoDB/Postgres |
+------------------+------------------+------------------+
```

### 1.1. API Gateway / Router Layer (FastAPI)
Acts as the entry point for all service-to-service communication. Exposes endpoints for scheduling OCR jobs, checking duplicate status, and tracking long-running tasks.
- **`/api/ocr/process` (POST):** Receives file URLs and webhook callback metadata; validates the request, generates a `job_id`, updates MongoDB status to `queued`, and dispatches a Celery task.
- **`/api/duplicate-check` (POST):** Synchronously accepts text or metadata to check for duplicates in the pgvector database.
- **`/api/jobs/{job_id}/status` (GET):** Reads MongoDB to check current job processing state (`queued`, `processing`, `completed`, `failed`).
- **`/health` (GET):** Checks availability of Redis, PostgreSQL, and MongoDB.
- **`/metrics` (GET):** Exposes Prometheus/Application-level metrics.

### 1.2. Asynchronous Processing Worker Layer (Celery)
Consists of dedicated background workers running Celery to isolate heavy CPU/Memory operations.
- **`process_receipt_task`:** 
  1. Retrieves receipt bytes from Redis ephemeral byte cache (`ocr:file_bytes:<sha256>`), falling back to network download (S3/Supabase) on cache miss. Enforces pre-OCR quality checks (`check_image_quality`) across source images/PDF pages (non-overridable; multi-page PDFs reject only if all pages fail). Checks 90-day SHA-256 result cache (`ocr:file_hash:<sha256>`, versioned with `OCR_CACHE_VERSION = 2`); serves cache hit only when `cache_version == 2`, `total_amount` and valid non-gobbly `vendor_name` are present, OCR text is legible, and `review_reasons` contains no `handwriting_or_illegible` / `total_amount_missing` (otherwise bypasses cache and re-extracts).
  2. Applies OpenCV filters (e.g., adaptive thresholding, deskewing).
  3. **Fast path (early exit):** runs a single cheap Tesseract pass over the preprocessed image (`read_fast`, PSM 6). If the reading's receipt-aware anchor score clears `FAST_PATH_ANCHOR_SCORE` (6.0), extraction runs against this single pass; when the money reconciles, a total is present, AND a valid transaction date is extracted (`fast_path_sufficient`), the receipt ships immediately — skipping the multi-pass pool entirely. When the first pass scores below the threshold or misses mandatory fields, a second cheap pass (`read_fast_fallback`) over the `flat` rendering at PSM 11 gets one more try before the pool, rescuing clean receipts whose best-effort rendering degrades (e.g. deskew/denoise hurting that particular image). Otherwise the worker **escalates**: PaddleOCR and the full Tesseract variant × PSM pool run concurrently, selecting the strongest reading by anchor scoring while retaining all candidates for amount/item reconciliation; failed engines degrade independently. PaddleOCR receives the orientation-corrected image (`correct_orientation`), ensuring sideways (90°/270°) captures are read upright. Tall/narrow receipts (aspect ≥ 2.0, e.g. long grocery POS slips) get `text_det_limit_side_len=512` in `read_paddle` — measured ~30% faster with identical line/character output (the default 960px limit blows the internal image up to ~3820px). Supporting readings scoring below `primary.score / 2.0` are dropped from `combined_text` so Tesseract garbage never pollutes the LLM prompt. Targeted header/footer crop recoveries (`region_*`) are cleanly appended as supporting readings and excluded from full-document layout/item parsing to prevent localized noise pollution. Bounding boxes with vertical overlap and a right-side amount/value column undergo guarded visual row grouping in `group_lines`. Item parsing executes dual-pass candidate evaluation (marker-gated and markerless) with lookahead name buffering for multi-line POS layouts (name above quantity multiplier) and trailing description folding (bundle modifiers). Store-code names (uppercase + mixed alphanumeric tokens like `EP025G`) are kept verbatim — exempt from dictionary and LLM normalization. Positional quantity parsing handles leading, trailing, and split-line quantity multipliers while strictly isolating trailing tax flags (`[VTEZSYN]`) from legitimate item counts.
  4. Generates a 384-dimensional semantic embedding via `sentence-transformers` (`all-MiniLM-L6-v2`) — computed **once** per job and reused for both duplicate detection and pgvector storage.
  5. Stores raw text, confidence, and metadata in MongoDB.
  6. Inserts the embedding vector into PostgreSQL.
  7. Performs a duplicate lookup via pgvector.
  8. Triggers the callback webhook to post results back to the caller.

### 1.3. Persistence & Cache Layer
- **Redis:** Message broker for Celery, ephemeral byte handoff cache (`ocr:file_bytes:<url_sha256>`, TTL 10m) between API validation and Celery worker execution, and 90-day SHA-256 result cache (`ocr:file_hash:<content_sha256>`).
- **MongoDB:** Flexible metadata storage. No relational constraints, allowing arbitrary line items, confidence scores, and raw OCR outputs to be stored as a single document.
- **PostgreSQL (with pgvector):** Primary relational engine storing document embeddings and executing cosine similarity queries.

---

## 2. Data Flow & Integration Points

### 2.1. Ingestion & Processing Data Flow
The sequence diagram below represents the end-to-end lifecycle of a receipt upload and OCR processing workflow:

```mermaid
sequenceDiagram
    participant Caller as Upstream Service (e.g. SERMS)
    participant API as OCR FastAPI API
    participant Queue as Redis Message Queue
    participant Worker as Celery Worker
    participant DB as MongoDB & PostgreSQL
    
    Caller->>API: POST /api/ocr/process {file_url, callback_url, receipt_id} (X-API-KEY header)
    API->>API: Verify API Key
    API->>DB: Create job entry (status: queued)
    API->>Queue: Enqueue process_receipt_task
    API-->>Caller: 202 Accepted {job_id, status: queued}
    
    Worker->>Queue: Fetch task
    Worker->>API: Update job status (processing)
    Worker->>Worker: Download file & Run OpenCV Pre-processing
    Worker->>Worker: Run PaddleOCR + Tesseract candidate selection
    Worker->>Worker: Run Sentence-Transformers (Create Vector)
    Worker->>DB: Save raw text & metadata (Mongo) and Vector (Postgres)
    Worker->>Worker: Perform duplicate detection in PostgreSQL pgvector
    Worker->>Caller: POST callback_url {job_id, ocr_data, duplicate_found} (X-API-KEY header)
    Worker->>DB: Update job status (completed)
```

### 2.2. Authentication & Security
- **Service-to-Service Authentication:** All REST API endpoints require a pre-shared API Key passed in the `X-API-KEY` HTTP header. 
- **Webhook Security:** Outbound webhook callbacks sent from the Celery workers to the upstream caller also attach the `X-API-KEY` header to authenticate the payload on the receiver's end.
- **CORS Settings:** No CORS configuration is exposed or permitted because this service is solely accessed backend-to-backend. No browser clients communicate directly with the OCR Pipeline.

---

## 3. Configuration & Environment
The microservice is configured using environment variables loaded at runtime via Pydantic Settings.

| Variable | Type | Default | Description |
|---|---|---|---|
| `APP_NAME` | string | `ocr-pipeline` | Name of the service. |
| `APP_ENV` | string | `development` | Service runtime environment (`development`, `production`). |
| `APP_PORT` | integer | `8010` | Port FastAPI listens on inside the container. |
| `SERMS_API_KEY` | string | — | Pre-shared key for authenticating incoming API requests. |
| `CALLBACK_API_KEY` | string | — | API key attached to outgoing webhook callbacks. |
| `LLM_PROVIDER` | string | `gemini` | Active LLM assist provider (`gemini`). |
| `GEMINI_API_KEY` | string | — | Google AI Studio API key for `gemini` LLM provider. |
| `GEMINI_MODEL` | string | `gemini-2.0-flash` | Gemini model name used (`gemini-2.0-flash`). |
| `GEMINI_BASE_URL` | URL string | `https://generativelanguage.googleapis.com/v1beta` | Base URL for Google AI Studio REST endpoints. |
| `GEMINI_TIMEOUT` | float | `15.0` | Timeout in seconds for Gemini API assist calls. |
| `ENABLE_LLM_ITEM_NORMALIZATION` | boolean | `true` | Whether to invoke Gemini for complex line-item noise normalization. |
| `REDIS_URL` | URL string | `redis://ocr_redis:6379/0` | URL for Celery message broker. |
| `MONGODB_URL` | URL string | `mongodb://ocr_mongo:27017` | Database connection string for MongoDB. |
| `POSTGRES_URL` | URL string | — | Async pgvector database connection string. |
| `EMBEDDING_MODEL` | string | `all-MiniLM-L6-v2` | Model name used for text embedding. |
| `DUPLICATE_SIMILARITY_THRESHOLD` | float | `0.85` | Cosine similarity cutoff for flagging duplicates. |
| `DUPLICATE_DAYS_WINDOW` | integer | `90` | Timeframe in days to look back for duplicate receipts. |
| `OMP_NUM_THREADS` / `OMP_THREAD_LIMIT` | integer | `1` | Container-level OpenMP caps for worker Tesseract fallback processes. |
| `FILE_CACHE_BYTE_TTL` | integer | `600` | TTL in seconds for ephemeral image byte handoff between FastAPI and Celery worker (10 minutes). |
| `FILE_CACHE_RESULT_TTL` | integer | `7776000` | TTL in seconds for identical receipt SHA-256 result cache (90 days). |
| `RATE_LIMIT_ENABLED` | boolean | `true` | Enable/disable API rate limiting middleware. |
| `RATE_LIMIT_WINDOW_SECONDS` | integer | `60` | Duration of the sliding fixed-window bucket in seconds. |
| `RATE_LIMIT_OCR_PER_MINUTE` | integer | `30` | Per-service limit for `POST /api/ocr/process`. |
| `RATE_LIMIT_DUPLICATE_PER_MINUTE` | integer | `60` | Per-service limit for `POST /api/duplicate-check`. |
| `RATE_LIMIT_READ_PER_MINUTE` | integer | `120` | Per-service limit for `/api/jobs/*` and `/api/metrics`. |
| `RATE_LIMIT_HEALTH_PER_MINUTE` | integer | `60` | Per-IP limit for `/api/health` and `/`. |
| `RATE_LIMIT_AUTH_FAIL_PER_MINUTE` | integer | `15` | Per-IP limit for failed/unauthenticated attempts on protected endpoints before HTTP 429. |
| `IMAGE_QUALITY_MAX_SEGMENTS` | integer | `6` | Maximum number of image segments accepted for multi-part long receipt processing. |
| `IMAGE_QUALITY_FADED_MAX_INK_DEPTH` | float | `55.0` | Minimum 99th-percentile shadow-normalized paper ink depth (0–255) required before pre-OCR `faded` rejection. |
| `IMAGE_QUALITY_FADED_P95_INK_DEPTH` | float | `22.0` | Minimum 95th-percentile ink depth paired with `IMAGE_QUALITY_FADED_MIN_INK_RATIO` for washed-out paper detection. |
| `IMAGE_QUALITY_FADED_MIN_INK_RATIO` | float | `0.005` | Minimum visible ink stroke pixel ratio (`ink_depth >= 40`) on the paper region. |
| `IMAGE_QUALITY_FADED_ZONE_INK_DEPTH` | float | `65.0` | Per-zone 99th-percentile ink depth threshold used by the post-OCR Tier 2 faded fallback gate. |
| `OCR_MAX_ITEMS` | integer | `250` | Maximum number of line items extracted per receipt (handles tall/grocery receipts without truncation). |
| `OCR_VIRTUAL_TILING` | boolean | `true` | Automatically tile single tall receipts (`height >= 1800` & `aspect >= 2.8`) into overlapping strips before OCR to preserve text sharpness. |

Colocated with the warm-model settings, the provider bounds what it feeds the model: only the receipt header (~3500 chars) plus a fixed totals tail (~2500 chars) are sent for selection/semantics/subtotal calls (`_bound_context`), dropping the long itemized middle that would otherwise tax CPU prefill with noise. Vendor/location names live in the header and totals/tax wording in the footer, so bounding preserves the regions the model actually answers from.

## 2.3 Financial semantics stage
> **Architectural Transition:** The LLM integration transitioned from local CPU-hosted Ollama (`qwen2.5:1.5b` / `qwen3:1.7b`) to Google AI Studio (`gemini-2.0-flash`). This transition eliminates local container cold reload delays, reduces host memory overhead by ~2 GB, and enables real-time batch line-item normalization.

After deterministic baseline extraction, the worker conditionally asks Google AI Studio (`gemini-2.0-flash`, JSON mode) for **one consolidated structured response** covering vendor choice, location, tax/currency semantics, and subtotal verification. The prompt permits only tax basis, confidence/evidence, currency, closed-list vendor/location picks, and a subtotal; it cannot invent amounts outside the offered lists. Every field is validated by the caller against its closed list before use, so a wrong answer stays bounded and a hallucinated one is rejected exactly as before.

Responses are accepted only at confidence >= 0.75 with evidence grounded in OCR and otherwise fail soft. The fast path deliberately skips the model (dictionary-only normalization, `use_llm=False`): when a single pass reconciles the receipt it does so without paying the LLM round trip.

Deterministic receipt wording and grounded arithmetic outrank the model. Caller context outranks receipt/OCR context; country is only a fallback prior. The final deterministic extraction is rerun with accepted semantics before verification and reconciliation. Exclusive receipts may use an independently grounded net/subtotal plus tax to compute a callback total; unknown basis never authorizes that substitution.

Tax-basis fallbacks are per-country so Malaysian receipts stay deterministic offline: `MY` receipts carrying `SST`/`GST` wording are treated as exclusive (tax added on top of the subtotal), which lets `total_sales = net + tax` derive even when the model assist is unavailable. Currency detection ignores the `Sdn. Bhd.` company suffix (a common Malaysian register suffix) so it is never misread as the `BHD` currency code. Invoice-number lookup (`find_invoice_match` / `find_invoice_number`) applies NFKC normalization (handling full-width PaddleOCR punctuation) and scores candidates across tiered labels (`strong`: Invoice / SI / OR / Receipt; `medium`: Check / Bill / Trans / Ref / Order; `weak`: bare `No.` / `No,` / `No:` / `Nº`), accepting alphanumeric prefixes (`A008763`, `R-2547`), 3–20 chars (up to 30 on strong labels), digit-body OCR confusion fixes (`O→0`, `I/l/|→1`, `S→5`, `B→8`) mirrored in `grounding.py`, single-fragment space splits (`00 353825`), next-line values within the same reading, and cross-reading consensus, while whitelist-guarding bare `No.` (start of line, after title, or after a left-column TIN/date) and rejecting TIN/phone/date/money shapes and BIR printer/accreditation footers. When `invoice_number` is missing and `has_invoice_hint` detects a header title or unmatched label, fast-path single-image and multi-segment flows run top-30% CLAHE crop recovery (`read_region_recovery`). `SegmentAnalysis` tracks `invoice_tier` so `_has_identity_conflict` only splits multi-segment uploads on same-tier invoice mismatches, and `OCR_CACHE_VERSION = 3` invalidates older cached results.

### 2.3.1 Store Location & Address Extraction
Location extraction retrieves the store/merchant premises and locality from receipt headers and guarded footers:
1. **Multi-Line Assembly & Permissive Filtering:** Address lines often contain abbreviations, numbers, and ZIP codes that fail naive dictionary word checks (`looks_like_words`). `looks_like_address_line` validates lines with digit/letter ratios common to suite/unit numbers and postal codes. Consecutive valid address lines (up to 3 lines) are concatenated into unified, comma-separated candidate addresses.
2. **Locality Coverage & Premises Recognition:** Candidate recognition encompasses thoroughfares (`st`, `ave`, `rd`, `blvd`, `pkwy`, `dr`, `lane`, `jalan`), premises (`unit`, `suite`, `flr`, `bldg`, `tower`, `mall`, `square`), Philippines regional/city/barangay anchors (NCR, Makati, Manila, Cebu, Davao, Cavite, Laguna, etc.), US state codes and metropolitan areas, and Southeast Asian localities (MY, BN, SG).
3. **Anti-Hallucination & Boundary Guards:**
   - **Customer Section Marker Guards:** When lines matching `SOLD TO:`, `CUSTOMER NAME:`, `BILL TO:`, or `Business Address:` appear, header address collection halts immediately to avoid extracting customer details as merchant locations.
   - **Printer Accreditation Exclusions:** Lines containing `PRINTERS ACCREDITATION`, `AUTHORITY TO PRINT`, `DATE OF ATP`, or `PTU` immediately terminate header reading so print-shop addresses (`LILEDAU PRINTERS ...`) are never extracted.
   - **Vendor Name De-duplication:** Lines matching the selected `vendor_name` are rejected from address candidates and prohibited from entering consecutive address chains.
4. **Dictionary Protection & Grounding:** Post-processing normalizer excludes `location` from dictionary corrections so culinary/item lexicons never corrupt street or town names. Grounding verification checks multi-clause address strings by splitting on commas and verifying constituent clauses against OCR evidence.

## 2.4 Multi-Segment & Long Receipt Pipeline
Long thermal receipts (e.g., supermarket runs with 20–100+ items) frequently present either as multiple overlapping uploaded photos (`file_urls`) or a single high-aspect-ratio panorama. Processing them through monolithic image stitching or single-pass detector resize causes acute issues: duplicated seam items, detector downscaling blur, and Tesseract thread thrashing on anchorless middle segments.

The long-receipt pipeline addresses this via:
1. **Parallel Ingestion, EXIF Normalization, Multi-Check Quality & Suppression:** All segments download concurrently via `asyncio.gather`. Non-PDF images are EXIF-normalized up front via `apply_exif_orientation` (used in `load_images()`, `check_image_quality()`, `is_faded_image()`, and `has_faded_ink_signal()`) so strip tiling, vertical 3-zone slicing, pre-OCR checks, and OCR operate on upright dimensions. Rather than stopping on the first failure, `check_image_quality` evaluates all applicable checks — size (`too_small`), darkness (`too_dark`), shadow-normalized paper-masked faded ink (`faded`, including regionally faded slips with weak body contrast `p95_ink < 45` and at least one severely faded zone), 3-zone Laplacian variance blur on tall images (`height >= 2.0 * width`, `blurry`), and non-receipt heuristics (`not_a_receipt`, skipping slow Tesseract OSD when an earlier check already failed) — recording every triggered code in `detected_issues`. Non-receipt face detection is guarded to `min(height, width) >= 60` px and checks frontal (`haarcascade_frontalface_default.xml`, `minNeighbors=7`, area ratio `>= max_face_ratio`, default `0.04`) plus left/right profile faces (`haarcascade_profileface.xml` on both unflipped and horizontally flipped grayscale arrays, calibrated to `minNeighbors=9` and `profile_min_ratio = max(max_face_ratio * 1.5, 0.06)` to prevent false positives on receipt/table edges) alongside saturation vs. horizontal text edge density. If all four pre-OCR gate groups fail (`too_small`, `too_dark` or `faded`, `blurry`, and `not_a_receipt`), `check_image_quality` returns `rejection_code="quality_failed"` with the general `QUALITY_FAILED_REASON` while preserving all raw flags in `detected_issues`. Otherwise suppression and priority select a single user-facing `rejection_code` in strict order `not_a_receipt > too_small > too_dark > faded > blurry`: `not_a_receipt` suppresses quality flags, and `too_dark` / `faded` suppress `blurry`. Multi-segment and multi-page failure selection (`select_quality_failure`) prioritizes `not_a_receipt > quality_failed > faded > first failure`. Raw `detected_issues` are persisted internally in MongoDB `quality_check` (both on FastAPI `422` job creation and Celery worker `_reject_post_ocr` updates), while HTTP `422` and callback contracts emit only the winning `rejection_code`. All pre-OCR quality rejections remain strictly non-overridable regardless of `force_process` (both in FastAPI and in the Celery worker, where multi-page PDFs fail only if all pages fail).
2. **Post-OCR & Post-Verify Rejection Gates (`faded`, `not_a_receipt`, `unreadable`):** Partially or regionally faded receipts proceed through pooled OCR and CLAHE region recovery (`read_region_recovery`). Unconditionally after OCR (even when `force_process=True`): (1) `_is_post_ocr_faded` rejects with `rejection_code="faded"` and a reason naming missing critical fields (`Total Amount`, `Transaction Date`, `Merchant Name`); (2) `not is_likely_receipt` rejects with `rejection_code="not_a_receipt"`. After `verify()` + `compute_confidence()` run, `_evaluate_post_verify_rejection` validates completeness, grounding, and garbled-OCR (`looks_illegible`, `looks_gobbly_ocr`, `is_gobbly_vendor_name` — ignoring POS VAT flags, `×`, and uppercase SKU/store-code tokens, and scaling noise counts by line density on long `>25`-line receipts): rejecting as `rejection_code="unreadable"` if `total_amount` is missing (without target-reconciled `>= 3` items or a legible `>= 3`-item receipt with valid `vendor_name` and `transaction_date`), `vendor_name` is missing/gobbly when unreconciled, `>= 2` critical fields are missing, `verify()` rejected any critical field, or OCR text is illegible/gobbly (`combined_illegible` or `primary_gobbly and not is_reconciled`), naming missing fields and/or garbled text.
2. **Segment Density Scoring, Margin Guard & Auto-Ordering:** Each segment is scored for `header_score`, `body_score`, and `footer_score` based on tax anchors (`TIN`, `Date`, `Invoice`), item density (`x`, `@`, decimal prices), and payment summaries (`Subtotal`, `Cash`, `Change`). Segments are ordered topologically `(header -> body segments -> footer)`. A strong caller-order bias (`3.0`) and margin guard (`margin >= 3.0` plus verified seam overlap or anchor advantage) prevent accidental reordering of ambiguous middle segments.
3. **Density-Aware Fast-Path:** Middle segments typically contain dense item rows with zero header anchors. Standard fast-path anchor requirements (`score >= 6.0`) are relaxed for middle segments that show dense item structure (`>= 5` item lines, confidence `>= 0.70`), allowing them to complete in the fast-path stage without escalation.
4. **Text-Level Seam Deduplication & Barcode Matching:** Instead of pixel-level image stitching, each segment is OCR-read independently in parallel. Text lines from successive segments are aligned across a 30-line seam window using normalized text similarity, price matching, and 7-digit barcode suffix/substring overlap. Overlapping seam rows are deduplicated with pixel coordinate translation (`top_offset`), producing a seamless vertical reading while eliminating duplicate items and populating unified anchor scores.
5. **Virtual Strip Tiling for Tall Images & Multi-Part Segments:** When a single tall receipt (`height >= 1800` and `aspect_ratio >= 2.8`) or tall segment in `file_urls` is received and `ocr_virtual_tiling` is enabled, it is automatically sliced into overlapping strips (1200–1400px height with 150px vertical overlap, capped at 10 strips total). Each strip is OCR'd and stitched via text-level seam deduplication, keeping horizontal resolution crisp without triggering detector downscaling.
6. **Split-Line & Multi-Token Grocery Parsing:** Item parser handles split-line and inline grocery formats where the quantity line precedes, follows, or accompanies the price line (`2 x 14.75` or `2 @ 14.75` before/after/inline with `29.50 V`), correctly associating unit price, line total, and item barcode/description.
7. **Near-Reconciliation & Closest-Basis Selection:** For receipts with `>= 3` items, if line items sum within `<= 3%` of printed subtotal/total, the items are emitted with `near_reconciled = True`, and the composite confidence score is capped at `0.79` (`REASON_NEAR_RECONCILED`). Even when unreconciled, the parser selects the price basis (`unit_price` vs `line_total`) closest to the target total so unit prices are multiplied by quantity appropriately.
8. **Targeted Header/Footer Contrast Recovery:** If deterministic extraction lacks a `total_amount` or `vendor_name`/`vendor_tax_id`, the pipeline executes targeted high-contrast (CLAHE + upscale + denoise) crop OCR on the tail (bottom 35%) or head (top 30%), attaching recovered lines to supporting readings without re-running whole-receipt Tesseract passes.
9. **Missing-Total Line Item Emission & Review Surfacing:** When a cut-off slip contains `>= 3` parsed items with a non-null `subtotal` target (real `near_reconciled`) OR is a legible, non-faded receipt with valid `vendor_name`, `transaction_date`, and `>= 3` parsed items (matching QAD S-21), it completes with `needs_manual_review = True` (score capped at `0.50` / `0.79` so SERMS routes it to `flagged`). Targetless 3-item slips that are faded or also missing `vendor_name`/`transaction_date` still trigger `faded`/`unreadable` rejection.
10. **Bounded LLM Context:** Prompts sent to Gemini are bounded to 2000 head + 2000 tail characters to focus attention on the header and totals regions while reducing token overhead.
11. **Smart Multi-Receipt Grouping & Split Callbacks (`app/core/segment_merger.py`, `app/core/pipeline.py`):** When `file_urls` has `>= 2` segments, `POST /api/ocr/process` only returns synchronous HTTP `422` when **all** non-PDF segments fail `check_image_quality`; mixed-quality batches queue to the worker (`202 Accepted`). In the worker, passing segments undergo fast OCR (preserving virtual strips per tall source image via `_parent_segment_index`) and are analyzed deterministically (`analyze_segment`) for vendor, normalized TIN, invoice number, transaction date, currency, footer total, and header/footer completeness (`is_self_contained`). `group_segments_into_receipts` splits self-contained receipts or identity-conflicting segments (`_has_identity_conflict`), while keeping virtual strips together and stitching overlapping (`_evaluate_item_seam_overlap`, filtering generic boilerplate like `THANK YOU`, `OFFICIAL RECEIPT`, `VATABLE SALE`, `VAT (12%)`, `VAT EXEMPT`, `ZERO RATED`, `CUSTOMER COPY`, `POS`, `BIR`, `TIN`) or complementary fragments ordered via `order_segments()`. If a batch contains pre-OCR failing segments alongside any incomplete fragment, the whole job rejects with `select_quality_failure`; if passing groups are complete receipts, failing segments are emitted as isolated rejected `SplitReceiptPayload` entries. When `total_groups > 1`, each group runs region recovery, `_extract_with_assists`, post-OCR/verify gates, pgvector duplicate detection, and intra-batch duplicate detection (`>= duplicate_similarity_threshold`), dispatching Group 0 with `segment_indices` and Groups `1..G-1` in `split_receipts` via `send_callback_with_response` and storing pgvector embeddings for Group 0 and any completed child IDs returned in `data.split_receipt_ids`.

## 2.5 Deterministic Date Extraction & Grounding
Date extraction (`app/core/extractors.py`, `app/core/grounding.py`, `app/core/anchors.py`) enforces strict deterministic resolution:
1. **Multi-Format Coverage:**
   - **Numeric Formats:** Supports `YYYY[-/.]MM[-/.]DD`, `MM[-/.]DD[-/.]YYYY`, `DD[-/.]MM[-/.]YYYY`, and 2-digit years with optional apostrophe (`MM/DD/'YY`). Lookaround boundaries `(?<!\d)` and `(?!\d)` permit hyphenated, slashed, dotted, and spaced separators (`08 / 11 / 2026`).
   - **Textual Month Formats:** Comprehensive coverage of month names and abbreviations (`Nov 11, 2026`, `Nov 11, '26`, `11-Nov-2026`, `11/Nov/2026`, `11th of November, 2026`). Strict multi-character separator requirements prevent accidental grouping of trailing digits.
   - **POS Boundary Safety:** Safely extracts dates adjacent to day-of-week tokens and timestamps (`07/31/2026(Fri) 12:47:42`, `2026-07-30T17:54:07`).
2. **Locale Priority & Auto-Swap:** Default month-first ordering applies to `PH` and `US` locales. Unambiguous day values (`> 12`) automatically trigger day-month swaps across all formats.
3. **Scoped OCR Noise Character Recovery:** Where standard regexes miss candidates due to optical character substitution, targeted character mapping recovers digits (`O`/`o` $\to$ `0`, `I`/`l`/`|` $\to$ `1`, `S`/`s` $\to$ `5`, `B` $\to$ `8`) within bounded date tokens without distorting textual words.
4. **Proximity-Aware Scoring & Expiry Discrimination:** Candidates are scored using token-span distance from positive labels (`Date:`, `Txn Date:`, `Billing Date:`) and 1-line label lookbacks. Lines containing adjacent timestamps receive confidence boosts (+1.0). Negative context markers (`EXPIRES`, `EXPIRY`, `VALID UNTIL`) selectively penalize only the candidate closest to the expiry keyword, allowing genuine transaction dates on the same line (`03/06/2016 05:25 PM EXPIRES 06/04/16`) to retain positive ranking.
5. **Timezone Ceiling:** Rejects future dates with a 1-day tolerance (`today + timedelta(days=1)`) to resolve UTC worker clock vs. Philippine Standard Time (`UTC+8`) calendar drift.
6. **Multi-Pass & Grounding Enforcement:** `app/core/grounding.py` normalizes OCR character streams and textual month patterns, preventing false-positive rejections. Fast-path early exit and multi-segment region recovery explicitly require `transaction_date` presence to guarantee receipts never bypass multi-pass reading when date fields are missing.
