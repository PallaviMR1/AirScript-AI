"""
AirScript AI
engines/recognition/ocr_engine.py

Stable public API:
    recognize(image_path: str, return_confidence: bool = False) -> str | dict

- If return_confidence is False (default), returns a plain string (legacy behavior).
- If return_confidence is True, returns a dict:
    {
      "text": "<full recognized text>",
      "words": [ {"word":"...", "confidence": 0.92}, ... ],
      "confidence": 0.87   # average confidence or None if not available
    }

This module prefers pytesseract when available and falls back gracefully while preserving
the legacy string API. It intentionally exposes a single function name with an optional
flag rather than multiple similarly named functions.
"""

from __future__ import annotations

import os
from typing import Optional, Dict, Any, List

import cv2
import numpy as np

# Optional dependency: pytesseract for robust OCR and confidences
try:
    import pytesseract  # type: ignore
    from pytesseract import Output  # type: ignore
except Exception:
    pytesseract = None
    Output = None


class OCREngine:
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        config may include:
          - language: OCR language (default 'eng')
          - debug: bool
        """
        self.config = config or {}
        self.language = self.config.get("language", "eng")
        self.debug = bool(self.config.get("debug", False))

    # Single unified API
    def recognize(self, image_path: str, return_confidence: bool = False) -> Any:
        """
        Recognize text from an image.

        - return_confidence=False -> returns str (legacy)
        - return_confidence=True  -> returns dict with keys: text, words, confidence
        """
        if not return_confidence:
            return self._recognize_string(image_path)

        # Attempt to return structured result with per-word confidences
        if pytesseract is not None and Output is not None:
            try:
                img = cv2.imread(image_path, cv2.IMREAD_COLOR)
                if img is None:
                    raise FileNotFoundError(f"Image not found: {image_path}")

                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                data = pytesseract.image_to_data(th, lang=self.language, output_type=Output.DICT)
                n = len(data.get("level", []))
                words: List[Dict[str, Any]] = []
                text_parts: List[str] = []
                confidences: List[float] = []

                for i in range(n):
                    word = str(data.get("text", [""])[i]).strip()
                    conf_raw = data.get("conf", ["-1"])[i]
                    try:
                        conf_val = float(conf_raw)
                    except Exception:
                        conf_val = -1.0
                    if word == "":
                        continue
                    if conf_val >= 0:
                        conf = conf_val / 100.0
                        confidences.append(conf)
                        words.append({"word": word, "confidence": conf})
                    else:
                        words.append({"word": word, "confidence": None})
                    text_parts.append(word)

                full_text = " ".join(text_parts).strip()
                avg_conf = (sum(confidences) / len(confidences)) if confidences else None

                return {"text": full_text, "words": words, "confidence": avg_conf}
            except Exception as e:
                if self.debug:
                    print("OCR confidence extraction failed:", e)
                # Fall back to plain string result wrapped in dict
                text = self._recognize_string(image_path)
                return {"text": text, "words": [], "confidence": None}

        # No confidence-capable backend: return best-effort text and empty confidences
        text = self._recognize_string(image_path)
        return {"text": text, "words": [], "confidence": None}

    # -------------------------
    # Internal helpers
    # -------------------------
    def _recognize_string(self, image_path: str) -> str:
        """
        Return recognized text as a string using the best available backend.
        """
        if pytesseract is not None:
            try:
                img = cv2.imread(image_path, cv2.IMREAD_COLOR)
                if img is None:
                    raise FileNotFoundError(f"Image not found: {image_path}")
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                text = pytesseract.image_to_string(th, lang=self.language)
                return text.strip()
            except Exception:
                if self.debug:
                    print("pytesseract string recognition failed, falling back to empty string.")
                return ""
        # If no OCR backend available, return empty string (caller should handle)
        return ""


# -------------------------
# Minimal self-test
# -------------------------
if __name__ == "__main__":
    engine = OCREngine(config={"language": "eng", "debug": True})
    os.makedirs("outputs", exist_ok=True)
    tmp = "outputs/_ocr_test.png"
    try:
        # Create a simple test image
        img = 255 * np.ones((120, 400, 3), dtype=np.uint8)
        cv2.putText(img, "Test OCR 123", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
        cv2.imwrite(tmp, img)

        # Legacy string API
        s = engine.recognize(tmp)
        assert isinstance(s, str)

        # New metadata API
        meta = engine.recognize(tmp, return_confidence=True)
        assert isinstance(meta, dict) and "text" in meta

        print("ocr_engine.py self-test passed.")
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
