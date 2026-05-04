import logging
import re
import tempfile
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def export_to_pdf(state: dict, output_path: Optional[str] = None) -> str:
    """
    Export research session to a formatted PDF.
    Returns the path to the generated PDF file.
    """
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.lib import colors
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, HRFlowable, ListFlowable, ListItem
        )
    except ImportError as exc:
        raise RuntimeError("reportlab is required for PDF export. Run: pip install reportlab") from exc

    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        output_path = tmp.name

    topic = state.get("topic", "Research Report")
    summary = state.get("summary", "")
    notes = state.get("notes", "")
    sources = state.get("sources", [])
    follow_up_questions = state.get("follow_up_questions", [])
    user_answers = state.get("user_answers", [])

    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        rightMargin=inch,
        leftMargin=inch,
        topMargin=inch,
        bottomMargin=inch,
    )

    styles = getSampleStyleSheet()
    style_title = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=20,
        textColor=colors.HexColor("#1a1a2e"),
        spaceAfter=6,
    )
    style_h1 = ParagraphStyle(
        "H1", parent=styles["Heading1"], fontSize=14,
        textColor=colors.HexColor("#16213e"), spaceAfter=4
    )
    style_body = ParagraphStyle(
        "Body", parent=styles["Normal"], fontSize=10,
        leading=14, spaceAfter=6
    )
    style_bullet = ParagraphStyle(
        "Bullet", parent=style_body, leftIndent=20, bulletIndent=10
    )

    story = []

    # Title
    story.append(Paragraph(f"Research Report: {_esc(topic)}", style_title))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#16213e")))
    story.append(Spacer(1, 12))

    # Summary
    if summary:
        story.append(Paragraph("Executive Summary", style_h1))
        for para in summary.split("\n\n"):
            if para.strip():
                story.append(Paragraph(_esc(para.strip()), style_body))
        story.append(Spacer(1, 8))

    # Notes (markdown stripped to plain sections)
    if notes:
        story.append(HRFlowable(width="100%", thickness=0.5, color=colors.grey))
        story.append(Spacer(1, 6))
        story.append(Paragraph("Detailed Research Notes", style_h1))
        _render_markdown_notes(notes, story, style_h1, style_body, style_bullet)
        story.append(Spacer(1, 8))

    # Follow-up Q&A
    if follow_up_questions and user_answers:
        story.append(Paragraph("Follow-up Q&A", style_h1))
        for q, a in zip(follow_up_questions, user_answers):
            story.append(Paragraph(f"<b>Q:</b> {_esc(q)}", style_body))
            story.append(Paragraph(f"<b>A:</b> {_esc(a)}", style_bullet))
        story.append(Spacer(1, 8))

    # Sources
    if sources:
        story.append(Paragraph("Sources", style_h1))
        for src in sources:
            story.append(Paragraph(f"• {_esc(src)}", style_bullet))

    doc.build(story)
    logger.info("PDF exported to %s", output_path)
    return output_path


def _esc(text: str) -> str:
    """Escape special XML/HTML characters for ReportLab Paragraph."""
    return (
        text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
    )


def _render_markdown_notes(notes: str, story, style_h1, style_body, style_bullet):
    """Parse basic markdown headings and bullets for PDF rendering."""
    for line in notes.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("## "):
            story.append(Spacer(1, 4))
            story.append(Paragraph(_esc(stripped[3:]), style_h1))
        elif stripped.startswith("# "):
            story.append(Paragraph(_esc(stripped[2:]), style_h1))
        elif stripped.startswith("- ") or stripped.startswith("* "):
            story.append(Paragraph(f"• {_esc(stripped[2:])}", style_bullet))
        elif re.match(r"^\d+\.\s", stripped):
            text = re.sub(r"^\d+\.\s", "", stripped)
            story.append(Paragraph(f"  {_esc(text)}", style_bullet))
        else:
            story.append(Paragraph(_esc(stripped), style_body))


