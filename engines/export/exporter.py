"""
AirScript AI

Document Exporter

Exports corrected text into

1. TXT
2. PDF
3. DOCX
"""

import os

from docx import Document

from reportlab.lib.pagesizes import A4

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
)

from reportlab.lib.styles import (
    getSampleStyleSheet,
)


class Exporter:

    def __init__(self):

        os.makedirs(
            "outputs",
            exist_ok=True,
        )

    # -----------------------------------------

    def export_txt(
        self,
        text,
        filename="outputs/output.txt",
    ):

        with open(
            filename,
            "w",
            encoding="utf-8",
        ) as file:

            file.write(text)

        return filename

    # -----------------------------------------

    def export_docx(
        self,
        text,
        filename="outputs/output.docx",
    ):

        document = Document()

        document.add_heading(
            "AirScript AI",
            level=1,
        )

        document.add_paragraph(
            text,
        )

        document.save(
            filename,
        )

        return filename

    # -----------------------------------------

    def export_pdf(
        self,
        text,
        filename="outputs/output.pdf",
    ):

        document = SimpleDocTemplate(
            filename,
            pagesize=A4,
        )

        styles = getSampleStyleSheet()

        story = []

        story.append(

            Paragraph(
                "<b>AirScript AI</b>",
                styles["Title"],
            )

        )

        story.append(

            Paragraph(
                text.replace(
                    "\n",
                    "<br/>",
                ),
                styles["BodyText"],
            )

        )

        document.build(
            story,
        )

        return filename

    # -----------------------------------------

    def export_all(
        self,
        text,
    ):

        txt = self.export_txt(text)

        pdf = self.export_pdf(text)

        docx = self.export_docx(text)

        return {

            "txt": txt,

            "pdf": pdf,

            "docx": docx,

        }