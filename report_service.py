"""
services/report_service.py — Generate PDF and CSV reports from contact data.
Uses ReportLab for PDFs and Pandas for CSVs.
"""

import csv
import io
import logging
import os
from datetime import datetime

logger = logging.getLogger(__name__)


def generate_csv(contacts: list, filename: str = None) -> str:
    """
    Generate a CSV file from a list of contact dicts.
    Returns the file path on disk.
    """
    try:
        from config import get_config
        cfg = get_config()
        os.makedirs(cfg.EXPORT_FOLDER, exist_ok=True)

        if not filename:
            filename = f"contacts_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.csv"
        filepath = os.path.join(cfg.EXPORT_FOLDER, filename)

        fieldnames = [
            "id", "person_a_name", "person_a_id", "person_b_name", "person_b_id", "person_b_is_mdr",
            "duration_seconds", "distance_meters", "risk_score",
            "risk_level", "shap_reasons", "zone", "timestamp",
        ]

        with open(filepath, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for c in contacts:
                d = c if isinstance(c, dict) else c.to_dict()
                if isinstance(d.get("shap_reasons"), list):
                    d["shap_reasons"] = "; ".join(d["shap_reasons"])
                writer.writerow(d)

        logger.info("CSV report generated: %s (%d rows)", filepath, len(contacts))
        return filepath
    except Exception as exc:
        logger.error("generate_csv error: %s", exc)
        return ""


def generate_pdf(contacts: list, hospital_name: str = "MedGuard Hospital",
                 filename: str = None) -> str:
    """
    Generate a styled PDF report using ReportLab.
    Returns the file path on disk.
    """
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
        )

        from config import get_config
        cfg = get_config()
        os.makedirs(cfg.EXPORT_FOLDER, exist_ok=True)

        if not filename:
            filename = f"report_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.pdf"
        filepath = os.path.join(cfg.EXPORT_FOLDER, filename)

        doc = SimpleDocTemplate(filepath, pagesize=A4,
                                leftMargin=20*mm, rightMargin=20*mm,
                                topMargin=20*mm, bottomMargin=20*mm)
        styles = getSampleStyleSheet()
        story = []

        # ── Header ────────────────────────────────────────────────────────────
        title_style = ParagraphStyle(
            "Title", parent=styles["Title"],
            fontSize=18, textColor=colors.HexColor("#0d6efd"),
        )
        story.append(Paragraph(f"🏥 {hospital_name}", title_style))
        story.append(Paragraph("MDR Patient Contact Risk Report", styles["Heading2"]))
        story.append(Paragraph(
            f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
            styles["Normal"]
        ))
        story.append(Spacer(1, 10*mm))

        # ── Summary ───────────────────────────────────────────────────────────
        total    = len(contacts)
        critical = sum(1 for c in contacts if (c.get("risk_level") if isinstance(c, dict) else c.risk_level) == "Critical")
        high     = sum(1 for c in contacts if (c.get("risk_level") if isinstance(c, dict) else c.risk_level) == "High")

        story.append(Paragraph(f"Total Contact Events: {total}", styles["Normal"]))
        story.append(Paragraph(f"Critical Risk Events:  {critical}", styles["Normal"]))
        story.append(Paragraph(f"High Risk Events:      {high}", styles["Normal"]))
        if total == 0:
            story.append(Paragraph("Executive Summary: No contact events in selected dataset.", styles["Normal"]))
        else:
            pct_high = ((high + critical) / total) * 100.0
            story.append(Paragraph(
                f"Executive Summary: {pct_high:.1f}% of events are High/Critical risk. Prioritise review of these encounters.",
                styles["Normal"],
            ))
        story.append(Spacer(1, 8*mm))

        # ── Table ─────────────────────────────────────────────────────────────
        headers = ["Person A", "Person B", "MDR?", "Duration(s)", "Dist(m)", "Risk Score", "Level", "SHAP Reasons", "Timestamp"]
        rows = [headers]

        for c in contacts:
            if isinstance(c, dict):
                d = c
            else:
                d = c.to_dict()
            rows.append([
                str(d.get("person_a_name") or d.get("person_a_id", ""))[:20],
                str(d.get("person_b_name") or d.get("person_b_id", ""))[:20],
                "Yes" if d.get("person_b_is_mdr") else "No",
                str(d.get("duration_seconds", "")),
                str(d.get("distance_meters", "")),
                f"{d.get('risk_score', 0):.2%}",
                d.get("risk_level", ""),
                ", ".join((d.get("shap_reasons") or [])[:2]) if isinstance(d.get("shap_reasons"), list) else str(d.get("shap_reasons", ""))[:40],
                str(d.get("timestamp", ""))[:16],
            ])

        tbl = Table(rows, repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND",  (0, 0), (-1, 0),  colors.HexColor("#0d6efd")),
            ("TEXTCOLOR",   (0, 0), (-1, 0),  colors.white),
            ("FONTSIZE",    (0, 0), (-1, -1), 8),
            ("GRID",        (0, 0), (-1, -1), 0.5, colors.HexColor("#dee2e6")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#f8f9fa")]),
            ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.append(tbl)

        doc.build(story)
        logger.info("PDF report generated: %s", filepath)
        return filepath
    except Exception as exc:
        logger.error("generate_pdf error: %s", exc)
        return ""
