"""Phase 11 Candidate-safe A4 PDF assessment report generator using ReportLab."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from io import BytesIO
import ipaddress
import os
import re
from typing import Any
from urllib.parse import urlparse
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.schemas.interview import (
    AssessmentReportRecord,
    InterviewRecord,
    InterviewTurnRecord,
)

_NAVY = colors.HexColor("#1B365D")
_TEAL = colors.HexColor("#0D9488")
_LIGHT_BG = colors.HexColor("#F1F5F9")
_BORDER = colors.HexColor("#CBD5E1")
_TEXT = colors.HexColor("#1E293B")
_MAX_ITEMS = 50
_MAX_CHARS = 1200
_MAX_PDF_BYTES = 5 * 1024 * 1024


class PDFRenderError(RuntimeError):
    """Raised when in-memory PDF generation fails or exceeds safety bounds."""


def safe_pdf_filename(interview_id: str) -> str:
    """Return a sanitized attachment filename for an interview PDF."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", interview_id).strip("_") or "session"
    return f"InterviewForge_Assessment_{cleaned[:64]}.pdf"


def _plain_text(value: Any, max_len: int = _MAX_CHARS) -> str:
    return ("" if value is None else str(value)).replace("\x00", "").strip()[:max_len]


def _safe_text(value: Any, max_len: int = _MAX_CHARS) -> str:
    return escape(_plain_text(value, max_len=max_len))


def _sanitize_url(raw_url: Any) -> str | None:
    if not isinstance(raw_url, str):
        return None
    parsed = urlparse(raw_url.strip())
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return None
    host = (parsed.hostname or "").lower()
    if host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".local"):
        return None
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return None
    except ValueError:
        pass
    return parsed.geturl()


def _resolve_fonts() -> tuple[str, str]:
    """Register a Unicode TrueType font when available on the host."""
    reg_path = r"C:\Windows\Fonts\arial.ttf"
    bold_path = r"C:\Windows\Fonts\arialbd.ttf"
    if os.path.exists(reg_path) and os.path.exists(bold_path):
        if "IFUnicode" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("IFUnicode", reg_path))
            pdfmetrics.registerFont(TTFont("IFUnicodeBold", bold_path))
        return "IFUnicode", "IFUnicodeBold"
    return "Helvetica", "Helvetica-Bold"


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    font_reg, font_bold = _resolve_fonts()
    return {
        "title": ParagraphStyle("IFTitle", parent=base["Heading1"], fontName=font_bold, fontSize=18, textColor=_NAVY, spaceAfter=4),
        "subtitle": ParagraphStyle("IFSub", parent=base["Normal"], fontName=font_reg, fontSize=10, textColor=_TEAL, spaceAfter=10),
        "h2": ParagraphStyle("IFH2", parent=base["Heading2"], fontName=font_bold, fontSize=11.5, textColor=_NAVY, spaceBefore=7, spaceAfter=3),
        "body": ParagraphStyle("IFBody", parent=base["Normal"], fontName=font_reg, fontSize=9.0, leading=11.5, textColor=_TEXT),
        "cell": ParagraphStyle("IFCell", parent=base["Normal"], fontName=font_reg, fontSize=8.5, leading=10.5, textColor=_TEXT),
        "muted": ParagraphStyle("IFMuted", parent=base["Normal"], fontName=font_reg, fontSize=8.0, leading=10.5, textColor=colors.HexColor("#475569")),
    }


def _draw_page_chrome(canvas: Any, doc: Any) -> None:
    font_reg, _ = _resolve_fonts()
    canvas.saveState()
    canvas.setFont(font_reg, 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(18 * mm, A4[1] - 12 * mm, "InterviewForge AI — Candidate Assessment Report")
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    canvas.drawString(18 * mm, 12 * mm, f"Generated: {ts}")
    canvas.drawRightString(A4[0] - 18 * mm, 12 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _difficulty_progression(turns: list[InterviewTurnRecord]) -> str:
    diffs = [t.difficulty for t in turns if t.consumed_scored_round]
    if not diffs:
        return "Not recorded"
    return " -> ".join(diffs[:_MAX_ITEMS])


def _append_summary_section(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    interview: InterviewRecord,
    report: AssessmentReportRecord,
    turns: list[InterviewTurnRecord],
) -> None:
    story.append(Paragraph("InterviewForge AI", styles["title"]))
    story.append(Paragraph("Adaptive Technical Interview Assessment Report", styles["subtitle"]))
    rows = [
        ["Interview ID", Paragraph(_safe_text(interview.interview_id, 128), styles["cell"]), "Completion Status", Paragraph(_safe_text(report.completion_status, 64), styles["cell"])],
        ["Target Role", Paragraph(_safe_text(interview.target_role or "Not specified", 160), styles["cell"]), "Seniority Level", Paragraph(_safe_text(interview.seniority, 64), styles["cell"])],
        ["Overall Score", f"{report.overall_score:.1f} / 100", "Completed Rounds", f"{interview.completed_scored_rounds} / {interview.planned_rounds}"],
        ["Generated At", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "", ""],
        ["Difficulty Path", Paragraph(_safe_text(_difficulty_progression(turns), 240), styles["cell"]), "", ""],
    ]
    tbl = Table(rows, colWidths=[30 * mm, 60 * mm, 32 * mm, 52 * mm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), _LIGHT_BG),
        ("BACKGROUND", (2, 0), (2, 2), _LIGHT_BG),
        ("SPAN", (1, 3), (3, 3)),
        ("SPAN", (1, 4), (3, 4)),
        ("TEXTCOLOR", (0, 0), (-1, -1), _TEXT),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, 2), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.5, _BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.extend([tbl, Spacer(1, 5)])


def _append_competency_table(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    report: AssessmentReportRecord,
) -> None:
    story.append(Paragraph("Competency Breakdown", styles["h2"]))
    items = report.competency_breakdown[:_MAX_ITEMS]
    if not items:
        story.append(Paragraph("No competency scores recorded.", styles["body"]))
        return
    rows = [["Competency / Skill", "Rounds Assessed", "Score (/ 100)"]]
    for item in items:
        skill = _plain_text(item.get("skill") or item.get("competency_id") or "Unknown", 120)
        rounds = _plain_text(item.get("rounds_assessed", 0), 16)
        score = item.get("average_score")
        assessed = item.get("assessed", score is not None)
        score_text = "Not assessed" if (score is None or not assessed) else f"{float(score):.1f}"
        rows.append([skill, rounds, score_text])
    tbl = Table(rows, colWidths=[96 * mm, 40 * mm, 38 * mm], repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), _NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _LIGHT_BG]),
        ("GRID", (0, 0), (-1, -1), 0.5, _BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.extend([tbl, Spacer(1, 4)])


def _format_gap_or_strength(item: Any) -> str:
    if isinstance(item, dict):
        if "concept_name" in item:
            name = _safe_text(item.get("concept_name"), 120)
            sev = _safe_text(item.get("severity", "medium"), 32)
            focus = _safe_text(item.get("improvement_focus", ""), 300)
            return f"<b>{name}</b> ({sev}): {focus}" if focus else f"<b>{name}</b> ({sev})"
        return _safe_text(item.get("summary") or item.get("title") or item)
    return _safe_text(item)


def _append_bullet_section(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    heading: str,
    items: list[Any],
    empty_msg: str,
) -> None:
    story.append(Paragraph(heading, styles["h2"]))
    if not items:
        story.append(Paragraph(_safe_text(empty_msg), styles["body"]))
        return
    for item in items[:_MAX_ITEMS]:
        story.append(Paragraph(f"&bull; {_format_gap_or_strength(item)}", styles["body"]))
    story.append(Spacer(1, 4))


def _append_resources_section(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    resources: list[dict[str, Any]],
) -> None:
    story.append(Paragraph("Personalized Learning Recommendations", styles["h2"]))
    if not resources:
        story.append(Paragraph("No additional learning resources recommended.", styles["body"]))
        return
    for res in resources[:_MAX_ITEMS]:
        title = _safe_text(res.get("title") or "Learning Resource", 160)
        reason = _safe_text(res.get("recommendation_reason") or "", 300)
        safe_url = _sanitize_url(res.get("url"))
        link_part = f' — <link href="{escape(safe_url)}"><u>{escape(safe_url)}</u></link>' if safe_url else ""
        detail = f": {reason}" if reason else ""
        story.append(Paragraph(f"&bull; <b>{title}</b>{detail}{link_part}", styles["body"]))
    story.append(Spacer(1, 6))


class PDFReportService:
    """In-memory bounded ReportLab PDF generator for completed interviews."""

    def __init__(self, *, max_concurrency: int = 2, timeout_seconds: float = 15.0) -> None:
        self._max_concurrency = max(1, max_concurrency)
        self._semaphore = asyncio.Semaphore(self._max_concurrency)
        self._timeout_seconds = timeout_seconds
        self._executor = ThreadPoolExecutor(max_workers=self._max_concurrency, thread_name_prefix="pdf-render")

    def close(self) -> None:
        """Shut down the bounded PDF rendering thread pool."""
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _render_sync(
        self,
        interview: InterviewRecord,
        report: AssessmentReportRecord,
        turns: list[InterviewTurnRecord],
    ) -> bytes:
        buf = BytesIO()
        doc = SimpleDocTemplate(
            buf,
            pagesize=A4,
            leftMargin=18 * mm,
            rightMargin=18 * mm,
            topMargin=16 * mm,
            bottomMargin=16 * mm,
            title=f"InterviewForge Assessment {interview.interview_id}",
            author="InterviewForge AI",
        )
        styles = _build_styles()
        story: list[Any] = []
        _append_summary_section(story, styles, interview, report, turns)
        _append_competency_table(story, styles, report)
        _append_bullet_section(story, styles, "Key Strengths", report.strengths, "No specific strengths recorded.")
        _append_bullet_section(story, styles, "Identified Knowledge Gaps", report.knowledge_gaps, "No knowledge gaps recorded.")
        _append_resources_section(story, styles, report.recommended_resources)
        disclaimer = (
            "Assessment Disclaimer: Scores and recommendations reflect automated rubric-based "
            "evaluation of finalized candidate responses in this session and should be reviewed "
            "alongside human hiring-manager judgment."
        )
        story.append(Paragraph(disclaimer, styles["muted"]))
        doc.build(story, onFirstPage=_draw_page_chrome, onLaterPages=_draw_page_chrome)
        return buf.getvalue()

    async def render_report_pdf(
        self,
        *,
        interview: InterviewRecord,
        report: AssessmentReportRecord,
        turns: list[InterviewTurnRecord],
    ) -> bytes:
        """Render a candidate-safe A4 PDF on a bounded worker thread."""
        await self._semaphore.acquire()
        loop = asyncio.get_running_loop()
        fut = loop.run_in_executor(self._executor, self._render_sync, interview, report, turns)
        fut.add_done_callback(lambda _f: self._semaphore.release())
        try:
            pdf_bytes = await asyncio.wait_for(asyncio.shield(fut), timeout=self._timeout_seconds)
        except (asyncio.CancelledError, TimeoutError):
            raise
        except Exception as exc:
            raise PDFRenderError(f"Failed to render PDF report: {type(exc).__name__}") from exc
        if not pdf_bytes.startswith(b"%PDF-") or len(pdf_bytes) > _MAX_PDF_BYTES:
            raise PDFRenderError("Generated PDF exceeded size limits or failed header validation.")
        return pdf_bytes
