# Phase 11 — PDF Assessment Report Generation

## Overview

Phase 11 adds in-memory A4 PDF assessment report generation (`app/services/pdf_report_service.py`) using `reportlab==5.1.3` Platypus and `BytesIO`, exposed via `GET /interviews/{interview_id}/report/pdf`.

## Architecture & Content

- **In-Memory Bounded Rendering:** `PDFReportService.render_report_pdf` uses a dedicated `ThreadPoolExecutor(max_workers=2)` with `asyncio.Semaphore(2)`, `asyncio.shield`, and a `Future` `done_callback` so timed-out/cancelled requests do not prematurely release rendering capacity while a worker thread is still running. Enforces a 15s timeout, 5 MB output limit, and `%PDF-` header check.
- **Unicode & Visual Inspection Limitation:** Registers TrueType `arial.ttf` / `arialbd.ttf` (`IFUnicode`) when available on the host (falling back to `Helvetica` otherwise). Local raster visual inspection (`pdftoppm`) is unavailable in this environment; PDF structure and extracted text are verified via `pypdf.PdfReader`.
- **Included Sections:** InterviewForge AI navy/teal branding, interview ID, target role and seniority, overall score out of 100, competency-wise score table, completed rounds, difficulty progression, strengths, knowledge gaps, personalized learning recommendations, assessment disclaimer, UTC timestamp, and page numbers.
- **No Score Recalculation:** Reuses persisted `InterviewRecord`, `AssessmentReportRecord`, and `InterviewTurnRecord` directly.

## Security Controls

- **Authorization & State Gate:** Enforces `require_candidate_session` (interview-bound `Bearer` token; 401/403) and requires `InterviewStatus.COMPLETED` (`409` if incomplete).
- **Candidate-Safe & XSS/XML Hardening:** All user-controlled text is escaped with `xml.sax.saxutils.escape`, `safe_pdf_filename` strips unsafe characters, resource links allow public `http`/`https` URLs only (rejecting `javascript:`, `file:`, and private/loopback hosts), and `Cache-Control: no-store` prevents proxy caching. No permanent PDF files are stored on disk.
