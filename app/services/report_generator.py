from __future__ import annotations

from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from app.core.config import Settings


class ReportGenerator:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.font_name = self._register_unicode_font()

    def _register_unicode_font(self) -> str:
        candidates = []
        if self.settings.pdf_font_path:
            candidates.append(Path(self.settings.pdf_font_path))
        candidates.extend(
            [
                Path("fonts/NotoSansTamil-Regular.ttf"),
                Path("fonts/DejaVuSans.ttf"),
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                Path("/usr/share/fonts/truetype/noto/NotoSansTamil-Regular.ttf"),
                Path("C:/Windows/Fonts/arialuni.ttf"),
            ]
        )
        for path in candidates:
            if path.exists():
                try:
                    pdfmetrics.registerFont(TTFont("ScoliosisUnicode", str(path)))
                    return "ScoliosisUnicode"
                except Exception:  # noqa: BLE001
                    continue
        return "Helvetica"

    def build_pdf(self, output_path: Path, payload: dict[str, Any], include_tamil: bool = True) -> int:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        document = SimpleDocTemplate(
            str(output_path),
            pagesize=A4,
            rightMargin=18 * mm,
            leftMargin=18 * mm,
            topMargin=18 * mm,
            bottomMargin=16 * mm,
            title=payload.get("title", "Scoliosis Report"),
            author="Scoliosis Quantum-Hybrid Engine",
        )

        styles = getSampleStyleSheet()
        styles.add(
            ParagraphStyle(
                name="ScoliosisTitle",
                parent=styles["Title"],
                fontName=self.font_name,
                fontSize=24,
                leading=28,
                alignment=TA_CENTER,
                textColor=colors.HexColor("#0F172A"),
                spaceAfter=10,
            )
        )
        styles.add(
            ParagraphStyle(
                name="ScoliosisHeading",
                parent=styles["Heading2"],
                fontName=self.font_name,
                fontSize=13,
                leading=16,
                textColor=colors.HexColor("#0F766E"),
                spaceBefore=8,
                spaceAfter=4,
            )
        )
        styles.add(
            ParagraphStyle(
                name="ScoliosisBody",
                parent=styles["BodyText"],
                fontName=self.font_name,
                fontSize=10.5,
                leading=14,
                textColor=colors.HexColor("#1F2937"),
            )
        )

        story: list[Any] = []
        story.append(Paragraph(payload.get("title", "Scoliosis Quantum-Hybrid Scoliosis Report"), styles["ScoliosisTitle"]))
        story.append(Paragraph("Generated from the recorded screening session data", styles["ScoliosisBody"]))
        story.append(Spacer(1, 6))

        survey = payload.get("survey", {}) if isinstance(payload.get("survey"), dict) else {}
        backphoto = payload.get("backphoto", {}) if isinstance(payload.get("backphoto"), dict) else {}
        xray = payload.get("xray", {}) if isinstance(payload.get("xray"), dict) else {}

        summary_rows = [
            ["Session ID", payload.get("session_id", "-")],
            ["Risk Level", str(payload.get("risk_level", "-")).title()],
            ["Quantum Confidence", f'{payload.get("quantum_confidence_score", 0):.2f}%'],
            ["Survey Score", f'{payload.get("survey_score", 0):.2f}%'],
            ["Back Photo Ensemble", f'{backphoto.get("ensemble_score", 0):.2f}%'],
            ["X-ray Cobb Angle", f'{xray.get("cobb_angle_degrees", 0):.2f}°'],
        ]
        summary_table = Table(summary_rows, colWidths=[40 * mm, 120 * mm])
        summary_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                    ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                    ("FONTNAME", (0, 0), (-1, -1), self.font_name),
                    ("FONTSIZE", (0, 0), (-1, -1), 10),
                    ("LEADING", (0, 0), (-1, -1), 13),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.append(summary_table)
        story.append(Spacer(1, 8))

        story.append(Paragraph("Patient Intake", styles["ScoliosisHeading"]))
        intake_rows = [
            ["Age", str(survey.get("age", "-"))],
            ["Gender", str(survey.get("gender", "-")).replace("_", " ").title()],
            ["Pain Level", str(survey.get("pain_level", "-"))],
            ["Family History", "Yes" if survey.get("family_history") else "No"],
            ["Shoulder Imbalance", "Yes" if survey.get("shoulder_imbalance_observed") else "No"],
            ["Waist Asymmetry", "Yes" if survey.get("waist_asymmetry_observed") else "No"],
            ["Rib Prominence", "Yes" if survey.get("rib_prominence_observed") else "No"],
            ["Posture Concern", "Yes" if survey.get("posture_concern") else "No"],
            ["Growth Spurt Recent", "Yes" if survey.get("growth_spurt_recent") else "No"],
        ]
        if survey.get("notes"):
            intake_rows.append(["Notes", str(survey.get("notes"))])
        intake_table = Table(intake_rows, colWidths=[42 * mm, 118 * mm])
        intake_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
                    ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                    ("FONTNAME", (0, 0), (-1, -1), self.font_name),
                    ("FONTSIZE", (0, 0), (-1, -1), 10),
                    ("LEADING", (0, 0), (-1, -1), 13),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.append(intake_table)
        story.append(Spacer(1, 8))

        story.append(Paragraph("Clinical Summary", styles["ScoliosisHeading"]))
        story.append(Paragraph(payload.get("clinical_summary", "No clinical summary available."), styles["ScoliosisBody"]))

        if backphoto:
            story.append(Paragraph("Back Photo Analysis", styles["ScoliosisHeading"]))
            backphoto_rows = [
                ["Detected Label", str(backphoto.get("detected_label", "-"))],
                ["Back Photo Cobb Angle", f'{backphoto.get("cobb_angle_degrees", 0):.2f}°'],
                ["Ensemble Score", f'{backphoto.get("ensemble_score", 0):.2f}%'],
                ["Asymmetry Score", f'{backphoto.get("asymmetry_score", 0):.2f}%'],
                ["Confidence", f'{backphoto.get("quantum_confidence_score", 0):.2f}%'],
            ]
            backphoto_table = Table(backphoto_rows, colWidths=[42 * mm, 118 * mm])
            backphoto_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEF2FF")),
                        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                        ("FONTNAME", (0, 0), (-1, -1), self.font_name),
                        ("FONTSIZE", (0, 0), (-1, -1), 10),
                        ("LEADING", (0, 0), (-1, -1), 13),
                        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ]
                )
            )
            story.append(backphoto_table)
            if backphoto.get("recommendations"):
                for recommendation in backphoto.get("recommendations", []):
                    story.append(Paragraph(f"• {recommendation}", styles["ScoliosisBody"]))
            story.append(Spacer(1, 6))

        if xray:
            story.append(Paragraph("X-ray Analysis", styles["ScoliosisHeading"]))
            xray_rows = [
                ["Severity", str(xray.get("severity_classification", "-")).replace("_", " ").title()],
                ["X-ray Cobb Angle", f'{xray.get("cobb_angle_degrees", 0):.2f}°'],
                ["Detection Score", f'{xray.get("detection_score", 0):.2f}%'],
                ["Curve Location", str((xray.get("cobb_angle") or {}).get("curve_location", "-")).title()],
            ]
            xray_table = Table(xray_rows, colWidths=[42 * mm, 118 * mm])
            xray_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#ECFEFF")),
                        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                        ("FONTNAME", (0, 0), (-1, -1), self.font_name),
                        ("FONTSIZE", (0, 0), (-1, -1), 10),
                        ("LEADING", (0, 0), (-1, -1), 13),
                        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ]
                )
            )
            story.append(xray_table)
            if xray.get("key_findings"):
                for finding in xray.get("key_findings", []):
                    story.append(Paragraph(f"• {finding.get('category', 'Finding')}: {finding.get('description', '')}", styles["ScoliosisBody"]))
            if xray.get("structured_recommendations"):
                for item in xray.get("structured_recommendations", []):
                    story.append(Paragraph(f"• {item.get('title', 'Recommendation')}: {item.get('description', '')}", styles["ScoliosisBody"]))
            if xray.get("exercise_tips"):
                for tip in xray.get("exercise_tips", []):
                    story.append(Paragraph(f"• {tip}", styles["ScoliosisBody"]))
            story.append(Spacer(1, 6))

        if include_tamil:
            story.append(Paragraph("தமிழ் குறிப்புகள்", styles["ScoliosisHeading"]))
            story.append(
                Paragraph(
                    payload.get("tamil_note", "இந்த அறிக்கை முன் பரிசோதனைக்கான தகவல். மருத்துவர் ஆலோசனை அவசியம்."),
                    styles["ScoliosisBody"],
                )
            )

        story.append(Paragraph("Recommendations", styles["ScoliosisHeading"]))
        for recommendation in payload.get("recommendations", []):
            story.append(Paragraph(f"• {recommendation}", styles["ScoliosisBody"]))

        story.append(Spacer(1, 8))
        story.append(Paragraph("Workflow Trace", styles["ScoliosisHeading"]))
        model_trace = payload.get("model_trace", [])
        for item in model_trace:
            story.append(Paragraph(f"• {item}", styles["ScoliosisBody"]))

        def draw_footer(canvas, doc):
            canvas.saveState()
            canvas.setStrokeColor(colors.HexColor("#E2E8F0"))
            canvas.line(doc.leftMargin, 16 * mm, A4[0] - doc.rightMargin, 16 * mm)
            canvas.setFont(self.font_name, 8)
            canvas.setFillColor(colors.HexColor("#475569"))
            canvas.drawString(doc.leftMargin, 10 * mm, "Scoliosis Quantum-Hybrid Scoliosis Intelligence Platform")
            canvas.drawRightString(A4[0] - doc.rightMargin, 10 * mm, f"Page {canvas.getPageNumber()}")
            canvas.restoreState()

        document.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)
        return 1
