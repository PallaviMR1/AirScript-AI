"""
AirScript AI
OCR Engine (production-grade, adaptive, v2)

Enhancements over previous version:
- Region segmentation (largest connected components -> regions)
- Line segmentation (horizontal projection per region)
- Deskew (per-region) using minAreaRect on ink pixels
- Per-line OCR with multiple preprocessing strategies and PSMs
- OCR voting / consensus across strategies and PSMs
- Character-level confidence approximation (word confidences distributed across chars)
- Character whitelist support
- Confidence-aware selection and per-line aggregation
- Parallel OCR across strategies/psms using ThreadPoolExecutor (optional)
- Improved failure codes and structured OCRResult
- Debug images for every stage when debug=True
- Caching by image hash

Notes:
- This module focuses on preparing and segmenting the image for Tesseract,
  running multiple adaptive strategies, and combining results with scoring/voting.
- It still uses Tesseract as the recognizer but extracts more structure and
  uses consensus to improve robustness for air handwriting.
"""

import os
import time
import hashlib
import re
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, List

import cv2
import numpy as np
import pytesseract
from concurrent.futures import ThreadPoolExecutor, as_completed

# -------------------------
# Result object
# -------------------------
@dataclass
class OCRResult:
    text: str
    confidence: float
    psm: int
    preprocessing: str
    image_size: Tuple[int, int]
    processing_time: float
    status: str  # OK, EMPTY_IMAGE, LOW_CONFIDENCE, BAD_PREPROCESSING, OCR_ENGINE_ERROR
    raw_data: Optional[Dict[str, Any]] = None  # raw pytesseract data for debugging
    per_line: Optional[List[Dict[str, Any]]] = None  # detailed per-line results


# -------------------------
# Utilities
# -------------------------
def _hash_image(image: np.ndarray) -> str:
    _, buf = cv2.imencode(".png", image)
    return hashlib.sha256(buf.tobytes()).hexdigest()


def _alphabetic_ratio(s: str) -> float:
    if not s:
        return 0.0
    letters = sum(1 for c in s if c.isalpha())
    return letters / max(1, len(s))


def _word_dictionary_ratio(words: List[str], dictionary: Optional[set]) -> float:
    if not words or not dictionary:
        return 0.0
    matches = sum(1 for w in words if w.lower() in dictionary)
    return matches / len(words)


_DEFAULT_DICT = {
    "the", "and", "to", "of", "a", "in", "is", "it", "you", "that", "he", "was",
    "for", "on", "are", "with", "as", "i", "his", "they", "be", "at", "one",
    "have", "this", "from", "or", "had", "by", "not", "word", "but", "what",
    "some", "we", "can", "out", "other", "were", "all", "there", "when", "up",
    "use", "your", "how", "said", "an", "each", "she"
}


# -------------------------
# OCR Engine
# -------------------------
class OCREngine:
    def __init__(
        self,
        tesseract_paths: Optional[list] = None,
        lang: str = "eng",
        oem: int = 3,
        debug: bool = False,
        whitelist: Optional[str] = None,
        cache_enabled: bool = True,
        small_dict: Optional[set] = None,
        max_workers: int = 4,
    ):
        self.lang = lang
        self.oem = int(oem)
        self.debug = bool(debug)
        self.whitelist = whitelist
        self.cache_enabled = bool(cache_enabled)
        self.dictionary = small_dict if small_dict is not None else _DEFAULT_DICT
        self.max_workers = max(1, int(max_workers))

        default_paths = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            os.environ.get("TESSERACT_PATH", ""),
        ]
        candidates = tesseract_paths if tesseract_paths is not None else default_paths
        self.available = False
        for p in candidates:
            if p and os.path.isfile(p):
                pytesseract.pytesseract.tesseract_cmd = p
                self.available = True
                break

        if self.debug:
            os.makedirs("outputs/ocr_debug", exist_ok=True)

        self._cache: Dict[str, OCRResult] = {}

    # -------------------------
    # Background detection
    # -------------------------
    def detect_background(self, gray: np.ndarray) -> str:
        if gray is None or gray.size == 0:
            return "white"
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        total = gray.size
        white_pct = hist[240:].sum() / total
        black_pct = hist[:16].sum() / total
        if white_pct > 0.80:
            return "white"
        if black_pct > 0.80:
            return "black"
        mean = float(np.mean(gray))
        return "white" if mean > 127 else "black"

    # -------------------------
    # Normalize (grayscale + ensure black on white)
    # -------------------------
    def normalize(self, image: np.ndarray, background: Optional[str] = None) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
        bg = background if background is not None else self.detect_background(gray)
        if bg == "black":
            gray = cv2.bitwise_not(gray)
        return gray

    # -------------------------
    # Deskew using minAreaRect on ink pixels
    # -------------------------
    def deskew(self, gray: np.ndarray) -> np.ndarray:
        if gray is None or gray.size == 0:
            return gray
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        coords = cv2.findNonZero(255 - bw)
        if coords is None:
            return gray
        rect = cv2.minAreaRect(coords)
        angle = rect[-1]
        if angle < -45:
            angle = 90 + angle
        # small angles ignored
        if abs(angle) < 0.5:
            return gray
        (h, w) = gray.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return rotated

    # -------------------------
    # Region segmentation: connected components -> regions
    # -------------------------
    def segment_regions(self, gray: np.ndarray, min_area: int = 200) -> List[np.ndarray]:
        if gray is None or gray.size == 0:
            return []
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        inv = cv2.bitwise_not(bw)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
        regions = []
        h, w = gray.shape[:2]
        # collect components above min_area
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < min_area:
                continue
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            ww = stats[i, cv2.CC_STAT_WIDTH]
            hh = stats[i, cv2.CC_STAT_HEIGHT]
            x0 = max(0, x - 8)
            y0 = max(0, y - 8)
            x1 = min(w, x + ww + 8)
            y1 = min(h, y + hh + 8)
            regions.append(gray[y0:y1, x0:x1])
        # fallback: if no regions, return whole image
        if not regions:
            regions = [gray]
        return regions

    # -------------------------
    # Line segmentation via horizontal projection
    # -------------------------
    def segment_lines(self, binary: np.ndarray, min_line_height: int = 8, gap_threshold: int = 8) -> List[np.ndarray]:
        if binary is None or binary.size == 0:
            return []
        # ensure binary is 0/255 with text black on white
        if np.mean(binary) < 127:
            binary = cv2.bitwise_not(binary)
        h, w = binary.shape[:2]
        proj = cv2.reduce(255 - binary, 1, cv2.REDUCE_AVG).reshape(-1)
        # find rows with ink
        ink_rows = proj > 5  # threshold
        lines = []
        start = None
        for i, val in enumerate(ink_rows):
            if val and start is None:
                start = i
            elif not val and start is not None:
                end = i
                if (end - start) >= min_line_height:
                    lines.append(binary[start:end, :])
                start = None
        if start is not None:
            end = h
            if (end - start) >= min_line_height:
                lines.append(binary[start:end, :])
        # merge very close lines
        merged = []
        if not lines:
            return [binary]
        # If lines are too many tiny slices, fallback to whole
        if len(lines) > 20:
            return [binary]
        return lines

    # -------------------------
    # Remove small blobs
    # -------------------------
    def remove_small_blobs(self, binary: np.ndarray, min_area: int = 20) -> np.ndarray:
        if binary is None or binary.size == 0:
            return binary
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        out = np.zeros_like(binary)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= min_area:
                out[labels == i] = 255
        return out

    # -------------------------
    # Adaptive threshold & morphology (as before)
    # -------------------------
    def adaptive_threshold_and_morph(self, gray: np.ndarray) -> np.ndarray:
        if gray is None or gray.size == 0:
            return gray
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        var = float(np.mean(np.abs(lap)))
        if var < 5:
            th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 11, 2)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)
        elif var < 20:
            _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)
            th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)
        else:
            _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)
            th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)
        if np.mean(th) < 127:
            th = cv2.bitwise_not(th)
        th = self.remove_small_blobs(th, min_area=20)
        return th

    # -------------------------
    # Adaptive upscale
    # -------------------------
    def adaptive_upscale(self, binary: np.ndarray, target_min_height: int = 120) -> np.ndarray:
        if binary is None or binary.size == 0:
            return binary
        h, w = binary.shape[:2]
        if h >= target_min_height:
            return binary
        scale = max(1.0, target_min_height / float(h))
        if scale < 2.0:
            scale = 2.0
        elif scale < 3.0:
            scale = 3.0
        else:
            scale = 4.0
        new_w, new_h = int(w * scale), int(h * scale)
        up = cv2.resize(binary, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        return up

    # -------------------------
    # Preprocessing strategies (region/line-level)
    # -------------------------
    def _strategy_otsu(self, image: np.ndarray) -> np.ndarray:
        gray = self.normalize(image)
        deskewed = self.deskew(gray)
        cropped = self.crop_to_largest_component(deskewed) if hasattr(self, "crop_to_largest_component") else deskewed
        th = self.adaptive_threshold_and_morph(cropped)
        up = self.adaptive_upscale(th)
        return up

    def _strategy_adaptive(self, image: np.ndarray) -> np.ndarray:
        gray = self.normalize(image)
        deskewed = self.deskew(gray)
        cropped = self.crop_to_largest_component(deskewed) if hasattr(self, "crop_to_largest_component") else deskewed
        th = cv2.adaptiveThreshold(cropped, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY, 15, 6)
        if np.mean(th) < 127:
            th = cv2.bitwise_not(th)
        th = self.remove_small_blobs(th, min_area=20)
        up = self.adaptive_upscale(th)
        return up

    def _strategy_clahe(self, image: np.ndarray) -> np.ndarray:
        gray = self.normalize(image)
        deskewed = self.deskew(gray)
        cropped = self.crop_to_largest_component(deskewed) if hasattr(self, "crop_to_largest_component") else deskewed
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(cropped)
        th = self.adaptive_threshold_and_morph(enhanced)
        up = self.adaptive_upscale(th)
        return up

    # -------------------------
    # Choose PSM candidates
    # -------------------------
    def choose_psm_candidates(self, binary: np.ndarray) -> List[int]:
        h, w = binary.shape[:2]
        aspect = w / float(h) if h > 0 else 1.0
        if aspect > 4.0:
            return [7, 11, 8]
        if aspect < 0.5:
            return [7, 10, 11]
        if h < 60:
            return [8, 7, 11]
        return [7, 11, 8]

    # -------------------------
    # Run Tesseract and extract confidences (word-level)
    # -------------------------
    def run_tesseract_with_confidence(self, binary: np.ndarray, psm: int) -> Tuple[str, float, Dict]:
        config = f"--oem {self.oem} --psm {psm}"
        if self.whitelist:
            config += f" -c tessedit_char_whitelist={self.whitelist}"
        try:
            data = pytesseract.image_to_data(binary, lang=self.lang, config=config, output_type=pytesseract.Output.DICT)
            texts = data.get("text", [])
            confs = data.get("conf", [])
            words = []
            confidences = []
            for t, c in zip(texts, confs):
                if t is None:
                    continue
                t = str(t).strip()
                if t == "":
                    continue
                try:
                    cval = float(c)
                except Exception:
                    continue
                if cval < 20.0:
                    continue
                words.append(t)
                confidences.append(cval)
            avg_conf = float(np.mean(confidences)) if confidences else 0.0
            raw_text = " ".join(words).strip()
            return raw_text, avg_conf, data
        except Exception:
            return "", 0.0, {}

    # -------------------------
    # Character-level confidence approximation
    # -------------------------
    def approximate_char_confidence(self, raw_data: Dict) -> float:
        if not raw_data:
            return 0.0
        texts = raw_data.get("text", [])
        confs = raw_data.get("conf", [])
        total_chars = 0
        weighted = 0.0
        for t, c in zip(texts, confs):
            if not t or t.strip() == "":
                continue
            try:
                cval = float(c)
            except Exception:
                continue
            n = max(1, len(t))
            total_chars += n
            weighted += cval * n
        return float(weighted / total_chars) if total_chars else 0.0

    # -------------------------
    # Candidate scoring (improved)
    # -------------------------
    def score_candidate(self, text: str, confidence: float, raw_data: Dict) -> float:
        if not text:
            return 0.0
        words = [w for w in re.split(r"\s+", text) if w]
        alpha_ratio = _alphabetic_ratio(text)
        dict_ratio = _word_dictionary_ratio(words, self.dictionary)
        punct_count = sum(1 for c in text if not c.isalnum() and not c.isspace())
        punct_penalty = max(0.0, 1.0 - (punct_count / max(1, len(text))))
        length = len(text)
        length_score = min(1.0, length / 20.0)
        char_conf = self.approximate_char_confidence(raw_data)
        score = (
            0.45 * (confidence / 100.0)
            + 0.15 * (char_conf / 100.0)
            + 0.15 * alpha_ratio
            + 0.15 * dict_ratio
            + 0.05 * punct_penalty
            + 0.05 * length_score
        )
        return float(score)

    # -------------------------
    # Per-line consensus voting
    # -------------------------
    def consensus_vote(self, candidates: List[Tuple[str, float]]) -> Tuple[str, float]:
        """
        candidates: list of (text, score)
        Return best text and aggregated confidence.
        Use simple voting: highest score wins; if multiple similar strings, prefer exact matches.
        """
        if not candidates:
            return "", 0.0
        # group by normalized text
        norm_map: Dict[str, List[float]] = {}
        for txt, sc in candidates:
            key = txt.strip()
            if not key:
                continue
            norm_map.setdefault(key, []).append(sc)
        # compute aggregated score
        best_text = ""
        best_score = -1.0
        for k, scores in norm_map.items():
            agg = sum(scores) / len(scores)
            # small boost for longer words (more informative)
            agg += min(0.1, len(k) / 200.0)
            if agg > best_score:
                best_score = agg
                best_text = k
        return best_text, float(best_score)

    # -------------------------
    # Recognize image (main)
    # -------------------------
    def recognize_image(self, image: np.ndarray) -> OCRResult:
        start_time = time.time()
        if not self.available:
            return OCRResult("", 0.0, 0, "", (0, 0), 0.0, "OCR_ENGINE_ERROR", None, None)
        if image is None or image.size == 0:
            return OCRResult("", 0.0, 0, "", (0, 0), 0.0, "EMPTY_IMAGE", None, None)

        img_hash = _hash_image(image)
        if self.cache_enabled and img_hash in self._cache:
            return self._cache[img_hash]

        # Normalize and initial deskew for region segmentation
        gray = self.normalize(image)
        if self.debug:
            cv2.imwrite(f"outputs/ocr_debug/00_gray_{int(time.time()*1000)}.png", gray)

        # Segment regions
        regions = self.segment_regions(gray)
        if self.debug:
            for i, r in enumerate(regions):
                cv2.imwrite(f"outputs/ocr_debug/01_region_{i}_{int(time.time()*1000)}.png", r)

        all_lines_results = []
        final_lines = []

        strategies = {
            "otsu": self._strategy_otsu,
            "adaptive": self._strategy_adaptive,
            "clahe": self._strategy_clahe,
        }

        # Process each region independently (deskew, lines, per-line OCR)
        for ridx, region in enumerate(regions):
            # deskew region
            region_deskew = self.deskew(region)
            if self.debug:
                cv2.imwrite(f"outputs/ocr_debug/02_region_deskew_{ridx}_{int(time.time()*1000)}.png", region_deskew)

            # produce a binary for line segmentation using adaptive morph
            bin_for_lines = self.adaptive_threshold_and_morph(region_deskew)
            lines = self.segment_lines(bin_for_lines)
            if self.debug:
                for li, ln in enumerate(lines):
                    cv2.imwrite(f"outputs/ocr_debug/03_region{ridx}_line{li}_{int(time.time()*1000)}.png", ln)

            # For each line, run multiple strategies and PSMs, collect candidates
            for lidx, line in enumerate(lines):
                candidates = []  # (text, score, conf, psm, strategy, raw_data)
                # run strategies in parallel for speed
                with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
                    futures = []
                    for sname, sfunc in strategies.items():
                        futures.append(ex.submit(sfunc, line))
                    for fut in as_completed(futures):
                        try:
                            processed = fut.result()
                        except Exception:
                            processed = None
                        if processed is None or processed.size == 0:
                            continue
                        if self.debug:
                            ts = int(time.time()*1000)
                            cv2.imwrite(f"outputs/ocr_debug/04_line_proc_{ridx}_{lidx}_{ts}.png", processed)
                        psm_list = self.choose_psm_candidates(processed)
                        # run psm OCR sequentially (small list)
                        for psm in psm_list:
                            raw_text, avg_conf, raw_data = self.run_tesseract_with_confidence(processed, psm)
                            if not raw_text:
                                continue
                            score = self.score_candidate(raw_text, avg_conf, raw_data)
                            candidates.append((raw_text, score, avg_conf, psm, processed, raw_data))
                # If no candidates, try fallback: run simple Otsu on line
                if not candidates:
                    processed = self._strategy_otsu(line)
                    psm_list = self.choose_psm_candidates(processed)
                    for psm in psm_list:
                        raw_text, avg_conf, raw_data = self.run_tesseract_with_confidence(processed, psm)
                        if not raw_text:
                            continue
                        score = self.score_candidate(raw_text, avg_conf, raw_data)
                        candidates.append((raw_text, score, avg_conf, psm, processed, raw_data))

                # Build list for consensus
                vote_list = [(c[0], c[1]) for c in candidates]
                best_text, best_score = self.consensus_vote(vote_list)
                # pick best candidate details (highest score)
                best_detail = None
                best_conf = 0.0
                best_psm = 0
                best_prep = ""
                best_raw = None
                for txt, sc, conf, psm, proc, raw in candidates:
                    if txt == best_text and sc >= best_score - 1e-6:
                        best_detail = proc
                        best_conf = conf
                        best_psm = psm
                        best_prep = "mixed"
                        best_raw = raw
                        break
                if best_text:
                    line_result = {
                        "region": ridx,
                        "line_index": lidx,
                        "text": best_text,
                        "score": best_score,
                        "confidence": best_conf,
                        "psm": best_psm,
                        "preprocessing": best_prep,
                        "raw_data": best_raw,
                    }
                    all_lines_results.append(line_result)
                    final_lines.append(best_text)

        # Merge lines into final text with newlines
        final_text = "\n".join(final_lines).strip()
        elapsed = time.time() - start_time

        # Compute overall confidence as mean of per-line confidences
        if all_lines_results:
            avg_conf = float(np.mean([lr.get("confidence", 0.0) for lr in all_lines_results]))
        else:
            avg_conf = 0.0

        status = "OK" if final_text and avg_conf >= 30.0 else ("LOW_CONFIDENCE" if final_text else "BAD_PREPROCESSING")
        result = OCRResult(
            text=self.postprocess_text(final_text),
            confidence=avg_conf,
            psm=0,
            preprocessing="region_line_consensus",
            image_size=(image.shape[1], image.shape[0]),
            processing_time=elapsed,
            status=status,
            raw_data=None,
            per_line=all_lines_results,
        )

        if self.cache_enabled:
            self._cache[img_hash] = result

        return result

    # -------------------------
    # Recognize from file path
    # -------------------------
    def recognize(self, image_path: str) -> OCRResult:
        if not self.available:
            return OCRResult("", 0.0, 0, "", (0, 0), 0.0, "OCR_ENGINE_ERROR", None, None)
        if not os.path.isfile(image_path):
            return OCRResult("", 0.0, 0, "", (0, 0), 0.0, "EMPTY_IMAGE", None, None)
        image = cv2.imread(image_path)
        if image is None:
            return OCRResult("", 0.0, 0, "", (0, 0), 0.0, "EMPTY_IMAGE", None, None)
        return self.recognize_image(image)

    # -------------------------
    # Postprocess text
    # -------------------------
    def postprocess_text(self, text: str) -> str:
        if not text:
            return ""
        lines = [ln.strip() for ln in text.splitlines()]
        lines = [ln for ln in lines if ln]
        cleaned_lines = []
        for ln in lines:
            tokens = ln.split()
            tokens = [t for t in tokens if not re.fullmatch(r"[^\w\s]", t)]
            if tokens:
                cleaned_lines.append(" ".join(tokens))
        return "\n".join(cleaned_lines).strip()
