"""
AirScript AI

Document Exporter

Exports corrected text into

1. TXT
2. PDF  (via ReportLab)
3. DOCX (via python-docx)

Files are timestamped so exports never overwrite each other.
"""

import os
from html import escape
from datetime import datetime

from docx import Document

from reportlab.lib.pagesizes import A4

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
)

from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm


def _timestamped(ext: str, folder: str) -> str:
    """Return a timestamped output path inside folder."""
    os.makedirs(folder, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return os.path.join(folder, f"output_{ts}.{ext}")


class Exporter:

    def __init__(self, base_dir: str = "outputs"):
        self.base_dir = base_dir
        os.makedirs(base_dir, exist_ok=True)

    # -----------------------------------------

    def export_txt(self, text: str, filename: str = "") -> str:
        path = filename or _timestamped("txt", os.path.join(self.base_dir, "text"))
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        except Exception as e:
            print(f"[Exporter] TXT export failed: {e}")
            return ""
        return path

    # -----------------------------------------

    def export_docx(self, text: str, filename: str = "") -> str:
        path = filename or _timestamped("docx", os.path.join(self.base_dir, "text"))
        try:
            document = Document()
            document.add_heading("AirScript AI", level=1)
            document.add_paragraph(
                f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            )
            document.add_paragraph("")
            document.add_heading("Recognized & Corrected Text", level=2)
            document.add_paragraph(text)
            document.save(path)
        except Exception as e:
            print(f"[Exporter] DOCX export failed: {e}")
            return ""
        return path

    # -----------------------------------------

    def export_pdf(self, text: str, filename: str = "") -> str:
        path = filename or _timestamped("pdf", os.path.join(self.base_dir, "text"))
        try:
            doc = SimpleDocTemplate(
                path,
                pagesize=A4,
                leftMargin=2 * cm,
                rightMargin=2 * cm,
                topMargin=2 * cm,
                bottomMargin=2 * cm,
            )
            styles = getSampleStyleSheet()
            story = []
            story.append(Paragraph("<b>AirScript AI</b>", styles["Title"]))
            story.append(Spacer(1, 0.4 * cm))
            story.append(
                Paragraph(
                    f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                    styles["Normal"],
                )
            )
            story.append(Spacer(1, 0.6 * cm))
            story.append(
                Paragraph(
                    escape(text).replace("\n", "<br/>"),
                    styles["BodyText"],
                )
            )
            doc.build(story)
        except Exception as e:
            print(f"[Exporter] PDF export failed: {e}")
            return ""
        return path

    # -----------------------------------------

    def export_all(self, text: str) -> dict:
        txt  = self.export_txt(text)
        pdf  = self.export_pdf(text)
        docx = self.export_docx(text)
        return {"txt": txt, "pdf": pdf, "docx": docx}
