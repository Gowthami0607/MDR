"""
routes/report_routes.py — PDF and CSV report generation and download.
"""

import logging
import os

from flask import Blueprint, abort, flash, redirect, render_template, request, send_file, url_for
from flask_login import login_required

from utils.decorators import roles_required

logger = logging.getLogger(__name__)

report_bp = Blueprint("reports", __name__)


@report_bp.route("/")
@login_required
@roles_required("super_admin", "admin", "infection_control_officer", "doctor")
def index():
    """Reports overview page."""
    try:
        from models.contact_model import Contact
        start_date = request.args.get("start_date", "").strip()
        end_date = request.args.get("end_date", "").strip()
        risk_level = request.args.get("risk_level", "").strip()
        patient = request.args.get("patient", "").strip()
        contacts = Contact.get_filtered(
            start_date=start_date,
            end_date=end_date,
            risk_level=risk_level,
            patient=patient,
            limit=500,
        )
        contact_rows = [c.to_dict() for c in contacts]

        # Build simple node-link graph (person-to-person contact chains).
        node_index = {}
        edges = {}
        for row in contact_rows:
            a = row.get("person_a_name") or row.get("person_a_id") or "Unknown A"
            b = row.get("person_b_name") or row.get("person_b_id") or "Unknown B"
            for p in (a, b):
                if p not in node_index:
                    node_index[p] = {"id": p, "label": p}
            key = tuple(sorted([a, b]))
            edges.setdefault(key, 0)
            edges[key] += 1
        network_nodes = list(node_index.values())
        network_edges = [{"from": k[0], "to": k[1], "value": v} for k, v in edges.items()]

        return render_template(
            "reports.html",
            contacts=contacts,
            contact_rows=contact_rows,
            filters={
                "start_date": start_date,
                "end_date": end_date,
                "risk_level": risk_level,
                "patient": patient,
            },
            network_nodes=network_nodes,
            network_edges=network_edges,
        )
    except Exception as exc:
        logger.error("reports.index error: %s", exc)
        flash("Could not load report data.", "danger")
        return render_template(
            "reports.html",
            contacts=[],
            contact_rows=[],
            filters={"start_date": "", "end_date": "", "risk_level": "", "patient": ""},
            network_nodes=[],
            network_edges=[],
        )


@report_bp.route("/download/csv")
@login_required
@roles_required("super_admin", "admin", "infection_control_officer", "doctor")
def download_csv():
    """Generate and stream a CSV of recent contacts."""
    try:
        from models.contact_model import Contact
        from services.report_service import generate_csv

        contacts = [c.to_dict() for c in Contact.get_recent(limit=500)]
        filepath = generate_csv(contacts)

        if not filepath or not os.path.exists(filepath):
            flash("CSV generation failed.", "danger")
            return redirect(url_for("reports.index"))

        return send_file(
            filepath,
            mimetype="text/csv",
            as_attachment=True,
            download_name=os.path.basename(filepath),
        )
    except Exception as exc:
        logger.error("download_csv error: %s", exc)
        flash("Could not generate CSV.", "danger")
        return redirect(url_for("reports.index"))


@report_bp.route("/download/pdf")
@login_required
@roles_required("super_admin", "admin", "infection_control_officer", "doctor")
def download_pdf():
    """Generate and stream a PDF report."""
    try:
        from flask import current_app
        from models.contact_model import Contact
        from services.report_service import generate_pdf

        contacts     = [c.to_dict() for c in Contact.get_recent(limit=500)]
        hospital     = current_app.config.get("HOSPITAL_NAME", "MedGuard Hospital")
        filepath     = generate_pdf(contacts, hospital_name=hospital)

        if not filepath or not os.path.exists(filepath):
            flash("PDF generation failed.", "danger")
            return redirect(url_for("reports.index"))

        return send_file(
            filepath,
            mimetype="application/pdf",
            as_attachment=True,
            download_name=os.path.basename(filepath),
        )
    except Exception as exc:
        logger.error("download_pdf error: %s", exc)
        flash("Could not generate PDF.", "danger")
        return redirect(url_for("reports.index"))
