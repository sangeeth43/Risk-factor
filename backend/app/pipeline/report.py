from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.shared import Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)

from app.config import settings
from app.models import RiskReport


_SEV_COLOR = {"High": colors.HexColor("#b91c1c"), "Medium": colors.HexColor("#b45309"), "Low": colors.HexColor("#1d4ed8")}


def export_pdf(report: RiskReport) -> Path:
    out = settings.report_dir / f"{report.doc_id}_risk_report.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=LETTER, title="Contract Risk Report")
    styles = getSampleStyleSheet()
    h1 = styles["Heading1"]
    h2 = styles["Heading2"]
    body = styles["BodyText"]
    small = ParagraphStyle("small", parent=body, fontSize=9, textColor=colors.grey)

    story = []
    story.append(Paragraph("Contract Risk Report", h1))
    story.append(Paragraph(f"Document: <b>{report.filename}</b>", body))
    story.append(Paragraph(f"Doc ID: {report.doc_id}", small))
    story.append(Spacer(1, 0.2 * inch))

    summary_data = [["Category", "Count"]]
    for cat in settings.risk_categories:
        summary_data.append([cat, str(report.counts_by_category.get(cat, 0))])
    summary_data.append(["TOTAL", str(len(report.findings))])
    t = Table(summary_data, colWidths=[2.5 * inch, 1.0 * inch])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (1, 0), (1, -1), "CENTER"),
            ]
        )
    )
    story.append(Paragraph("Summary by Category", h2))
    story.append(t)
    story.append(Spacer(1, 0.2 * inch))

    sev_data = [["Severity", "Count"]]
    for sev in ("High", "Medium", "Low"):
        sev_data.append([sev, str(report.counts_by_severity.get(sev, 0))])
    st = Table(sev_data, colWidths=[2.5 * inch, 1.0 * inch])
    st.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (1, 0), (1, -1), "CENTER"),
            ]
        )
    )
    story.append(Paragraph("Summary by Severity", h2))
    story.append(st)

    story.append(PageBreak())
    story.append(Paragraph("Findings", h1))

    if not report.findings:
        story.append(Paragraph("No material risks detected.", body))
    else:
        for i, f in enumerate(report.findings, 1):
            color = _SEV_COLOR.get(f.severity, colors.black)
            header = (
                f"<b>#{i} — {f.category}</b> &nbsp; "
                f"<font color='{color.hexval()}'><b>[{f.severity}]</b></font> "
                f"&nbsp; <i>page {f.page}</i>"
            )
            story.append(Paragraph(header, h2))
            if f.affected_party:
                story.append(Paragraph(f"<b>Affected party:</b> {f.affected_party}", body))
            story.append(Paragraph(f"<b>Rationale:</b> {f.rationale}", body))
            story.append(Paragraph(f"<b>Mitigation:</b> {f.mitigation}", body))
            story.append(Paragraph(f"<b>Clause excerpt:</b> <i>{_escape(f.clause_excerpt)}</i>", body))
            story.append(Spacer(1, 0.15 * inch))

    doc.build(story)
    return out


def export_docx(report: RiskReport) -> Path:
    out = settings.report_dir / f"{report.doc_id}_risk_report.docx"
    d = Document()
    d.add_heading("Contract Risk Report", level=0)
    d.add_paragraph(f"Document: {report.filename}")
    d.add_paragraph(f"Doc ID: {report.doc_id}")

    d.add_heading("Summary by Category", level=1)
    tbl = d.add_table(rows=1, cols=2)
    tbl.style = "Light Grid Accent 1"
    tbl.rows[0].cells[0].text = "Category"
    tbl.rows[0].cells[1].text = "Count"
    for cat in settings.risk_categories:
        row = tbl.add_row().cells
        row[0].text = cat
        row[1].text = str(report.counts_by_category.get(cat, 0))

    d.add_heading("Summary by Severity", level=1)
    stbl = d.add_table(rows=1, cols=2)
    stbl.style = "Light Grid Accent 1"
    stbl.rows[0].cells[0].text = "Severity"
    stbl.rows[0].cells[1].text = "Count"
    for sev in ("High", "Medium", "Low"):
        row = stbl.add_row().cells
        row[0].text = sev
        row[1].text = str(report.counts_by_severity.get(sev, 0))

    d.add_heading("Findings", level=1)
    if not report.findings:
        d.add_paragraph("No material risks detected.")
    else:
        for i, f in enumerate(report.findings, 1):
            d.add_heading(f"#{i} — {f.category} [{f.severity}] (page {f.page})", level=2)
            if f.affected_party:
                p = d.add_paragraph()
                p.add_run("Affected party: ").bold = True
                p.add_run(f.affected_party)
            p = d.add_paragraph()
            p.add_run("Rationale: ").bold = True
            p.add_run(f.rationale)
            p = d.add_paragraph()
            p.add_run("Mitigation: ").bold = True
            p.add_run(f.mitigation)
            p = d.add_paragraph()
            run = p.add_run("Clause excerpt: ")
            run.bold = True
            ex = p.add_run(f.clause_excerpt)
            ex.italic = True
            ex.font.size = Pt(9)
            ex.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    d.save(out)
    return out


def _escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
    )
