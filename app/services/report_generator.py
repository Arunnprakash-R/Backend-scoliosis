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
                    pdfmetrics.registerFont(TTFont("SicilosisUnicode", str(path)))
                    return "SicilosisUnicode"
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
            title=payload.get("title", "Sicilosis Report"),
            author="Sicilosis Quantum-Hybrid Engine",
        )

        styles = getSampleStyleSheet()
        styles.add(
            ParagraphStyle(
                name="SicilosisTitle",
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
                name="SicilosisHeading",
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
                name="SicilosisBody",
                parent=styles["BodyText"],
                fontName=self.font_name,
                fontSize=10.5,
                leading=14,
                textColor=colors.HexColor("#1F2937"),
            )
        )

        story: list[Any] = []
        story.append(Paragraph(payload.get("title", "Sicilosis Quantum-Hybrid Scoliosis Report"), styles["SicilosisTitle"]))
        story.append(Paragraph("Back Photo powered by Roboflow | X-ray powered by Custom Quantum-Hybrid Deep Learning", styles["SicilosisBody"]))
        story.append(Spacer(1, 6))

        summary_rows = [
            ["Session ID", payload.get("session_id", "-")],
            ["Risk Level", str(payload.get("risk_level", "-")).title()],
            ["Quantum Confidence", f'{payload.get("quantum_confidence_score", 0):.2f}%'],
            ["Back Photo Ensemble", f'{payload.get("backphoto", {}).get("ensemble_score", 0):.2f}%'],
            ["X-ray Cobb Angle", f'{payload.get("xray", {}).get("cobb_angle_degrees", 0):.2f}°'],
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

        story.append(Paragraph("Clinical Summary", styles["SicilosisHeading"]))
        story.append(Paragraph(payload.get("clinical_summary", "No clinical summary available."), styles["SicilosisBody"]))

        if include_tamil:
            story.append(Paragraph("தமிழ் குறிப்புகள்", styles["SicilosisHeading"]))
            story.append(
                Paragraph(
                    payload.get("tamil_note", "இந்த அறிக்கை முன் பரிசோதனைக்கான தகவல். மருத்துவர் ஆலோசனை அவசியம்."),
                    styles["SicilosisBody"],
                )
            )

        story.append(Paragraph("Recommendations", styles["SicilosisHeading"]))
        for recommendation in payload.get("recommendations", []):
            story.append(Paragraph(f"• {recommendation}", styles["SicilosisBody"]))

        story.append(Spacer(1, 8))
        story.append(Paragraph("Model Trace", styles["SicilosisHeading"]))
        model_trace = payload.get("model_trace", [])
        for item in model_trace:
            story.append(Paragraph(f"• {item}", styles["SicilosisBody"]))

        def draw_footer(canvas, doc):
            canvas.saveState()
            canvas.setStrokeColor(colors.HexColor("#E2E8F0"))
            canvas.line(doc.leftMargin, 16 * mm, A4[0] - doc.rightMargin, 16 * mm)
            canvas.setFont(self.font_name, 8)
            canvas.setFillColor(colors.HexColor("#475569"))
            canvas.drawString(doc.leftMargin, 10 * mm, "Sicilosis Quantum-Hybrid Scoliosis Intelligence Platform")
            canvas.drawRightString(A4[0] - doc.rightMargin, 10 * mm, f"Page {canvas.getPageNumber()}")
            canvas.restoreState()

        document.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)
        return 1
