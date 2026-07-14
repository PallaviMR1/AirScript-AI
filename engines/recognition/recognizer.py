"""Compatibility adapter for the project's single supported OCR backend."""

from __future__ import annotations

import os
import tempfile

import cv2

from engines.recognition.ocr_engine import OCREngine


class OCRRecognizer:
    """Recognize a canvas image without requiring the unused EasyOCR package."""

    def __init__(self, config=None):
        self.engine = OCREngine(config=config)

    def recognize(self, image):
        if image is None:
            return ""
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            if not cv2.imwrite(path, image):
                return ""
            return self.engine.recognize(path)
        finally:
            if os.path.exists(path):
                os.remove(path)
