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

On Windows, Tesseract must be installed separately and its path set either:
  - Via PATH environment variable (add Tesseract-OCR folder to Windows PATH), OR
  - Via the TESSERACT_CMD env var, e.g.:
        set TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
"""

from __future__ import annotations

import os
import shutil
from typing import Optional, Dict, Any, List

import cv2
import numpy as np

# Optional dependency: pytesseract for robust OCR and confidences
try:
    import pytesseract  # type: ignore
    from pytesseract import Output  # type: ignore

    # ------------------------------------------------------------------
    # Windows: auto-locate Tesseract binary so users don't need to
    # manually set TESSDATA_PREFIX or add Tesseract to PATH.
    # Priority:
    #   1. TESSERACT_CMD environment variable (user override)
    #   2. PATH (already works if user added it)
    #   3. Common Windows default install location
    # ------------------------------------------------------------------
    _tess_cmd = os.environ.get("TESSERACT_CMD", "")
    if _tess_cmd and os.path.isfile(_tess_cmd):
        pytesseract.pytesseract.tesseract_cmd = _tess_cmd
    elif shutil.which("tesseract") is None:
        # Not in PATH — try the default Windows install path
        _default_paths = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            r"C:\Users\{}\AppData\Local\Programs\Tesseract-OCR\tesseract.exe".format(
                os.environ.get("USERNAME", "")
            ),
        ]
        for _p in _default_paths:
            if os.path.isfile(_p):
                pytesseract.pytesseract.tesseract_cmd = _p
                break
        else:
            # Try to call anyway — if Tesseract is in PATH it will work;
            # if not, pytesseract will raise a descriptive error at call time.
            pass

except Exception:
    pytesseract = None
    Output = None


def _tesseract_available() -> bool:
    """Return True if pytesseract and the Tesseract binary are both usable."""
    if pytesseract is None:
        return False
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


# Cache availability check (expensive call, only once at startup)
_TESS_OK: Optional[bool] = None


def _check_tess() -> bool:
    global _TESS_OK
    if _TESS_OK is None:
        _TESS_OK = _tesseract_available()
        if not _TESS_OK:
            print(
                "[OCR] WARNING: Tesseract OCR binary not found. "
                "Install Tesseract from https://github.com/tesseract-ocr/tesseract/releases "
                "and either add it to PATH or set the TESSERACT_CMD environment variable.\n"
                "  Example: $env:TESSERACT_CMD = 'C:\\Program Files\\Tesseract-OCR\\tesseract.exe'"
            )
        else:
            ver = pytesseract.get_tesseract_version()
            print(f"[OCR] Tesseract {ver} ready.")
    return _TESS_OK


def _preprocess_for_ocr(img: np.ndarray) -> np.ndarray:
    """
    Convert a canvas image to a clean binary image for best OCR accuracy.
    Handles both light (white bg + dark ink) and dark (dark bg + light ink) canvases.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Upscale 2x — Tesseract works best at ~300 DPI
    h, w = gray.shape
    gray = cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

    # Detect whether background is light or dark
    mean_val = gray.mean()
    if mean_val < 127:
        # Dark background (DARK theme) — invert so text is dark on white
        gray = cv2.bitwise_not(gray)

    # Denoise + threshold
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Erode the white background, which thickens the black ink
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    th = cv2.erode(th, kernel, iterations=1)

    return th


class OCREngine:
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        config may include:
          - language: OCR language (default 'eng')
          - debug: bool
          - psm: Tesseract page segmentation mode (default 6 = uniform block of text)
        """
        self.config = config or {}
        self.language = self.config.get("language", "eng")
        self.debug = bool(self.config.get("debug", False))
        # PSM 6 = assume a uniform block of text (good for handwriting on canvas)
        # PSM 7 = single text line (use if writing one line at a time)
        self.psm = int(self.config.get("psm", 6))

        # Trigger availability check at construction so the warning appears early
        _check_tess()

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
        if _check_tess() and Output is not None:
            try:
                img = cv2.imread(image_path, cv2.IMREAD_COLOR)
                if img is None:
                    raise FileNotFoundError(f"Image not found: {image_path}")

                th = _preprocess_for_ocr(img)
                cfg = f"--psm {self.psm}"
                data = pytesseract.image_to_data(th, lang=self.language,
                                                 output_type=Output.DICT,
                                                 config=cfg)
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
        if _check_tess():
            try:
                img = cv2.imread(image_path, cv2.IMREAD_COLOR)
                if img is None:
                    raise FileNotFoundError(f"Image not found: {image_path}")
                th = _preprocess_for_ocr(img)
                cfg = f"--psm {self.psm}"
                text = pytesseract.image_to_string(th, lang=self.language, config=cfg)
                return text.strip()
            except Exception as e:
                if self.debug:
                    print(f"pytesseract recognition failed: {e}")
                return ""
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
        print(f"Recognized: {repr(s)}")
        assert isinstance(s, str)

        # New metadata API
        meta = engine.recognize(tmp, return_confidence=True)
        assert isinstance(meta, dict) and "text" in meta
        print(f"Metadata: {meta}")

        print("ocr_engine.py self-test passed.")
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
