"""
AirScript AI
OCR Recognition Engine

Uses EasyOCR to recognize handwriting
from the writing canvas.
"""

import cv2
import easyocr


class OCRRecognizer:

    def __init__(self):

        print("Loading EasyOCR...")

        self.reader = easyocr.Reader(
            ['en'],
            gpu=False
        )

        print("EasyOCR Ready.")

    # --------------------------------------------

    def recognize(self, image):

        if image is None:
            return ""

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        results = self.reader.readtext(
            gray,
            detail=0,
            paragraph=True,
        )

        if len(results) == 0:
            return ""

        text = " ".join(results)

        return text.strip()