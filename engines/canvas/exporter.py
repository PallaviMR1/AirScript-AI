"""
AirScript AI
exporter.py (final)

Professional export engine for digital ink and OCR results.

Key improvements:
- Atomic file writes and robust verification (DRY architecture)
- PNG export with optional transparency and auto-cropping
- PDF export via Pillow with configurable DPI and page sizing
- DOCX export via python-docx embedding the image and optional recognized text
- Timestamped filenames and directory management
- Image validation and safe handling of alpha channels
- Graceful exception handling and cleanup of temporary files
- Rich return dictionaries with metadata for downstream UI/telemetry
- Minimal self-test when run as __main__
"""

from __future__ import annotations

import os
import cv2
import numpy as np
import tempfile
from datetime import datetime
from typing import Dict, Any, Optional, Tuple

# Lazy imports for optional dependencies
try:
    from PIL import Image
except Exception:
    Image = None

try:
    import docx
    from docx.shared import Inches
except Exception:
    docx = None


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _atomic_write_file(path: str, write_fn):
    """
    Helper to atomically write a file using a write function that accepts a file path.
    The write_fn should write to the provided path (string) and raise on failure.
    """
    dirpath = os.path.dirname(os.path.abspath(path)) or "."
    # OpenCV chooses its encoder from the filename extension.  Keeping the
    # target suffix on the temporary file is therefore essential for PNG
    # exports (and also makes the temporary file inspectable on failure).
    suffix = os.path.splitext(path)[1]
    fd, tmp = tempfile.mkstemp(dir=dirpath, suffix=suffix)
    os.close(fd)
    try:
        write_fn(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except Exception:
                pass


class CanvasExporter:
    def __init__(self, base_output_dir: str = "outputs"):
        """Initializes the exporter and ensures output directories exist."""
        self.base_dir = base_output_dir
        self.dirs = {
            "png": os.path.join(self.base_dir, "images"),
            "pdf": os.path.join(self.base_dir, "pdf"),
            "docx": os.path.join(self.base_dir, "docx"),
        }
        for p in self.dirs.values():
            _ensure_dir(p)

    # -------------------------
    # Utilities
    # -------------------------
    def _generate_filename(self, ext: str, prefix: str = "handwriting") -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return f"{prefix}_{timestamp}.{ext}"

    def _validate_image(self, image: np.ndarray) -> bool:
        """Ensures the image is a valid, non-empty NumPy array."""
        return image is not None and isinstance(image, np.ndarray) and image.size > 0

    def _ensure_bgr(self, image: np.ndarray) -> np.ndarray:
        """
        Convert image to BGR uint8 with 3 channels.
        If input has alpha, composite over white background.
        """
        if image is None:
            raise ValueError("Image is None")

        if image.ndim == 2:
            # grayscale -> BGR
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        if image.ndim == 3 and image.shape[2] == 4:
            # BGRA -> composite over white
            bgr = image[:, :, :3].astype(np.float32)
            alpha = (image[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
            white = np.ones_like(bgr) * 255.0
            comp = (bgr * alpha) + (white * (1.0 - alpha))
            return np.clip(comp, 0, 255).astype(np.uint8)

        if image.ndim == 3 and image.shape[2] == 3:
            return image.astype(np.uint8)

        raise ValueError("Unsupported image shape")

    def _ensure_rgba(self, image: np.ndarray) -> np.ndarray:
        """
        Return an RGBA uint8 image. If input has no alpha, add fully opaque alpha.
        """
        if image.ndim == 2:
            bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            alpha = np.full((bgr.shape[0], bgr.shape[1], 1), 255, dtype=np.uint8)
            return np.concatenate([bgr, alpha], axis=2)

        if image.ndim == 3 and image.shape[2] == 3:
            alpha = np.full((image.shape[0], image.shape[1], 1), 255, dtype=np.uint8)
            return np.concatenate([image, alpha], axis=2)

        if image.ndim == 3 and image.shape[2] == 4:
            return image.astype(np.uint8)

        raise ValueError("Unsupported image shape for RGBA conversion")

    def _crop_image(self, image: np.ndarray, bbox: Tuple[int, int, int, int], padding: int = 40) -> np.ndarray:
        """Crops the image to the bounding box with a safe padding margin."""
        h, w = image.shape[:2]
        min_x, min_y, max_x, max_y = bbox
        crop_min_x = max(0, int(min_x - padding))
        crop_min_y = max(0, int(min_y - padding))
        crop_max_x = min(w, int(max_x + padding))
        crop_max_y = min(h, int(max_y + padding))
        if crop_max_x <= crop_min_x or crop_max_y <= crop_min_y:
            return image
        return image[crop_min_y:crop_max_y, crop_min_x:crop_max_x]

    def _verify_file(self, filepath: str) -> Tuple[bool, int]:
        """Verifies the file was actually written to disk and has content."""
        if os.path.exists(filepath):
            size = os.path.getsize(filepath)
            return size > 0, size
        return False, 0

    # -------------------------
    # Public API
    # -------------------------
    def export(
        self,
        image: np.ndarray,
        format: str = "png",
        crop_bbox: Optional[Tuple[int, int, int, int]] = None,
        white_bg: bool = True,
        text_content: Optional[str] = None,
        png_transparent: bool = False,
        pdf_dpi: int = 300,
        docx_image_width_inches: float = 6.0,
    ) -> Dict[str, Any]:
        """
        Master export method. Routes to the specific format handler.
        """
        fmt = (format or "png").lower()

        if not self._validate_image(image):
            return {"success": False, "error": "Invalid or empty image provided."}

        # Preprocess: optional crop
        processed = image.copy()
        try:
            if crop_bbox:
                processed = self._crop_image(processed, crop_bbox)
        except Exception as e:
            return {"success": False, "error": f"Crop failed: {e}"}

        # Route
        try:
            if fmt == "png":
                return self._export_png(processed, white_bg=white_bg, transparent=png_transparent)
            elif fmt == "pdf":
                return self._export_pdf(processed, white_bg=white_bg, dpi=pdf_dpi)
            elif fmt == "docx":
                return self._export_docx(processed, text_content=text_content, image_width_inches=docx_image_width_inches)
            elif fmt == "all":
                return {
                    "png": self._export_png(processed, white_bg=white_bg, transparent=png_transparent),
                    "pdf": self._export_pdf(processed, white_bg=white_bg, dpi=pdf_dpi),
                    "docx": self._export_docx(processed, text_content=text_content, image_width_inches=docx_image_width_inches),
                }
            else:
                return {"success": False, "error": f"Unsupported format: {fmt}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # -------------------------
    # Format Handlers
    # -------------------------
    def _export_png(self, image: np.ndarray, white_bg: bool = True, transparent: bool = False) -> Dict[str, Any]:
        """Export PNG. If transparent=True, preserve alpha channel; otherwise composite over white."""
        filename = self._generate_filename("png")
        filepath = os.path.join(self.dirs["png"], filename)

        try:
            if transparent:
                rgba = self._ensure_rgba(image)
                if Image is None:
                    # Fallback: OpenCV can write 4-channel PNG
                    def write_fn(path):
                        if not cv2.imwrite(path, rgba):
                            raise IOError("OpenCV could not write PNG")
                    _atomic_write_file(filepath, write_fn)
                else:
                    pil = Image.fromarray(cv2.cvtColor(rgba, cv2.COLOR_BGRA2RGBA))
                    def write_fn(path):
                        pil.save(path, format="PNG")
                    _atomic_write_file(filepath, write_fn)
            else:
                bgr = self._ensure_bgr(image)
                def write_fn(path):
                    if not cv2.imwrite(path, bgr):
                        raise IOError("OpenCV could not write PNG")
                _atomic_write_file(filepath, write_fn)

            success, size = self._verify_file(filepath)
            h, w = image.shape[:2]
            return {
                "success": success,
                "format": "png",
                "path": filepath,
                "size_bytes": size,
                "resolution": f"{w}x{h}"
            }
        except Exception as e:
            try:
                if os.path.exists(filepath): os.remove(filepath)
            except Exception: pass
            return {"success": False, "error": f"PNG export failed: {e}"}

    def _export_pdf(self, image: np.ndarray, white_bg: bool = True, dpi: int = 300) -> Dict[str, Any]:
        """Export a single-page PDF containing the image. Requires Pillow."""
        if Image is None:
            return {"success": False, "error": "Pillow is required for PDF export (pip install Pillow)"}

        filename = self._generate_filename("pdf")
        filepath = os.path.join(self.dirs["pdf"], filename)

        try:
            bgr = self._ensure_bgr(image)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)

            def write_pdf(path):
                pil_img.save(path, "PDF", resolution=dpi)

            _atomic_write_file(filepath, write_fn=write_pdf)

            success, size = self._verify_file(filepath)
            return {"success": success, "format": "pdf", "path": filepath, "size_bytes": size}
        except Exception as e:
            try:
                if os.path.exists(filepath): os.remove(filepath)
            except Exception: pass
            return {"success": False, "error": f"PDF export failed: {e}"}

    def _export_docx(self, image: np.ndarray, text_content: Optional[str], image_width_inches: float = 6.0) -> Dict[str, Any]:
        """Export a DOCX document embedding the image and optional recognized text. Requires python-docx."""
        if docx is None:
            return {"success": False, "error": "python-docx is required for DOCX export (pip install python-docx)"}

        filename = self._generate_filename("docx")
        filepath = os.path.join(self.dirs["docx"], filename)

        # Create a temporary PNG to embed inside the DOCX
        tmpfd, tmp_png = tempfile.mkstemp(suffix=".png", dir=self.dirs["docx"])
        os.close(tmpfd)
        try:
            # Save a high-quality PNG to tmp_png
            bgr = self._ensure_bgr(image)
            cv2.imwrite(tmp_png, bgr)

            # Build docx
            doc = docx.Document()
            doc.add_heading("AirScript AI - Document Export", level=0)
            doc.add_paragraph(f"Exported on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            if text_content:
                doc.add_heading("Recognized Text", level=1)
                doc.add_paragraph(text_content)
            doc.add_heading("Digital Ink", level=1)
            
            try:
                doc.add_picture(tmp_png, width=Inches(float(image_width_inches)))
            except Exception:
                doc.add_picture(tmp_png)

            # Use helper to atomically save the .docx file
            def write_docx(path):
                doc.save(path)
                
            _atomic_write_file(filepath, write_fn=write_docx)

            success, size = self._verify_file(filepath)
            return {"success": success, "format": "docx", "path": filepath, "size_bytes": size}
        except Exception as e:
            try:
                if os.path.exists(filepath): os.remove(filepath)
            except Exception: pass
            return {"success": False, "error": f"DOCX export failed: {e}"}
        finally:
            # Ensure the temporary png is always cleaned up
            try:
                if os.path.exists(tmp_png):
                    os.remove(tmp_png)
            except Exception:
                pass


# -------------------------
# Minimal self-test
# -------------------------
if __name__ == "__main__":
    # Create a simple test image (white background with black stroke)
    h, w = 400, 800
    canvas = np.ones((h, w, 3), dtype=np.uint8) * 255
    cv2.line(canvas, (50, 200), (750, 200), (0, 0, 0), 6, lineType=cv2.LINE_AA)

    exporter = CanvasExporter(base_output_dir=tempfile.gettempdir())

    # PNG export
    res_png = exporter.export(canvas, format="png", white_bg=True)
    assert res_png.get("success") is True, f"PNG export failed: {res_png}"
    print("PNG export:", res_png)

    # PDF export (if Pillow available)
    res_pdf = exporter.export(canvas, format="pdf")
    if Image is None:
        assert res_pdf.get("success") is False and "Pillow" in res_pdf.get("error", ""), "Expected Pillow missing error"
    else:
        assert res_pdf.get("success") is True, f"PDF export failed: {res_pdf}"
    print("PDF export:", res_pdf)

    # DOCX export (if python-docx available)
    res_docx = exporter.export(canvas, format="docx", text_content="Hello world")
    if docx is None:
        assert res_docx.get("success") is False and "python-docx" in res_docx.get("error", ""), "Expected python-docx missing error"
    else:
        assert res_docx.get("success") is True, f"DOCX export failed: {res_docx}"
    print("DOCX export:", res_docx)

    print("CanvasExporter self-test completed.")
