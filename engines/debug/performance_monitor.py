"""
AirScript AI
performance_monitor.py

Enhanced PerformanceMonitor for real-time digital ink pipelines.

Improvements implemented:
- Robust tick() with dt clamping to avoid FPS skew on pauses
- Thread-safe optional mode (thread_safe=True)
- Consistent MAX_TIMING_SAMPLES for all stage timing deques
- measure() context manager records timings even if the block raises; increments error counters
- measure_async() helper to record externally measured durations
- get_stage_names(), get_stage_stats(stage) for detailed stage diagnostics (avg/median/95th)
- record_motion() normalized and safe against missing keys
- get_hud_stats() enriched with motion/ocr metrics and top stage percentiles
- to_dict() export and atomic save_log() with UTF-8 encoding and error handling
- Minimal unit-style assertions in __main__ demonstrating basic usage
"""

from __future__ import annotations

import time
import json
import os
import tempfile
import threading
import statistics
from collections import deque
from contextlib import contextmanager
from typing import Dict, Any, Optional, Deque, Tuple


class PerformanceMonitor:
    MAX_TIMING_SAMPLES = 120  # samples per stage for moving averages
    FPS_WINDOW = 60           # frames to average FPS over
    MAX_DT = 1.0              # clamp dt to 1 second to avoid huge FPS spikes
    MIN_DT = 1e-3             # minimum dt to avoid division by zero

    def __init__(self, thread_safe: bool = False):
        """
        thread_safe: if True, internal operations are protected by an RLock.
        """
        self._lock = threading.RLock() if thread_safe else None
        self.reset()

    # -------------------------
    # Lock helpers
    # -------------------------
    def _acquire(self):
        if self._lock:
            self._lock.acquire()

    def _release(self):
        if self._lock:
            self._lock.release()

    # -------------------------
    # Reset / Session
    # -------------------------
    def reset(self):
        """Hard reset for a new recording session."""
        self._acquire()
        try:
            self.session_start = time.perf_counter()
            self.last_frame_time = self.session_start
            self.frame_count = 0

            # Moving Averages (FPS)
            self.fps_window: Deque[float] = deque(maxlen=self.FPS_WINDOW)

            # Timings per stage
            self.timings: Dict[str, Deque[float]] = {}
            self.timing_errors: Dict[str, int] = {}

            # Tracking & Pipeline States
            self.hands_detected = 0
            self.hands_lost = 0
            self.pen_state = "IDLE"
            self.pen_confidence = 0.0

            # Motion Validator Stats
            self.motion_stats = {
                "added": 0,
                "rejected": 0,
                "total_attempts": 0,
                "max_jump": 0.0,
                "max_velocity": 0.0,
                "clamped": 0,
                "reasons": {
                    "duplicate": 0,
                    "discontinuity": 0,
                    "timeout": 0,
                    "speed_limit": 0
                }
            }

            # OCR Stats
            self.ocr_stats = {
                "runs": 0,
                "successful_runs": 0,
                "total_words": 0,
                "total_chars": 0,
                "total_time_ms": 0.0
            }

            # Last saved HUD snapshot time
            self._last_hud_time = self.session_start
        finally:
            self._release()

    # -------------------------
    # Core Profiling API
    # -------------------------
    def tick(self):
        """
        Marks the start of a new frame and calculates smoothed FPS.
        Should be called once per frame.
        """
        self._acquire()
        try:
            now = time.perf_counter()
            dt = now - self.last_frame_time if self.last_frame_time else now - self.session_start
            # Clamp dt to avoid huge spikes (e.g., when paused)
            if dt <= 0:
                dt = self.MIN_DT
            dt = max(self.MIN_DT, min(dt, self.MAX_DT))
            self.last_frame_time = now
            self.frame_count += 1
            # Append FPS sample
            fps_sample = 1.0 / dt if dt > 0 else 0.0
            self.fps_window.append(fps_sample)
        finally:
            self._release()

    @contextmanager
    def measure(self, stage_name: str):
        """
        Context manager to profile pipeline stages.
        Records duration in milliseconds into a bounded deque for the stage.
        If the measured block raises, the exception is re-raised after recording timing
        and incrementing an error counter for the stage.
        Usage:
            with monitor.measure("renderer"):
                render_frame()
        """
        start = time.perf_counter()
        exc = None
        try:
            yield
        except Exception as e:
            exc = e
            raise
        finally:
            duration_ms = (time.perf_counter() - start) * 1000.0
            self._record_timing(stage_name, duration_ms, error=exc is not None)

    def measure_async(self, stage_name: str, duration_ms: float, error: bool = False):
        """
        Record a timing measured externally (e.g., from another thread or async callback).
        """
        self._record_timing(stage_name, float(duration_ms), error=bool(error))

    def _record_timing(self, stage_name: str, duration_ms: float, error: bool = False):
        """Internal helper to append timing and track errors."""
        self._acquire()
        try:
            if stage_name not in self.timings:
                self.timings[stage_name] = deque(maxlen=self.MAX_TIMING_SAMPLES)
                self.timing_errors[stage_name] = 0
            self.timings[stage_name].append(float(duration_ms))
            if error:
                self.timing_errors[stage_name] += 1
        finally:
            self._release()

    # -------------------------
    # Module Integrations
    # -------------------------
    def record_tracking(self, hand_found: bool):
        """Record whether a hand was found this frame."""
        self._acquire()
        try:
            if hand_found:
                self.hands_detected += 1
            else:
                self.hands_lost += 1
        finally:
            self._release()

    def record_pen(self, state_name: str, confidence: float):
        """Record pen detector state and confidence."""
        self._acquire()
        try:
            self.pen_state = str(state_name)
            self.pen_confidence = float(confidence)
        finally:
            self._release()

    def record_motion(self, info: Dict[str, Any]):
        """
        Consumes the info dictionary directly from MotionValidator.
        Expected keys (best-effort): status ('accepted'|'rejected'), reason, clamped_velocity (bool),
        distance (float), velocity (float).
        """
        self._acquire()
        try:
            self.motion_stats["total_attempts"] += 1
            status = str(info.get("status", "")).lower()
            if status == "accepted":
                self.motion_stats["added"] += 1
            else:
                self.motion_stats["rejected"] += 1
                reason = str(info.get("reason", "unknown"))
                if reason in self.motion_stats["reasons"]:
                    self.motion_stats["reasons"][reason] += 1
                else:
                    # add unknown reason bucket
                    self.motion_stats["reasons"].setdefault(reason, 0)
                    self.motion_stats["reasons"][reason] += 1

            if info.get("clamped_velocity"):
                self.motion_stats["clamped"] += 1

            try:
                distance = float(info.get("distance", 0.0))
                if distance > self.motion_stats["max_jump"]:
                    self.motion_stats["max_jump"] = distance
            except Exception:
                pass

            try:
                velocity = float(info.get("velocity", 0.0))
                if velocity > self.motion_stats["max_velocity"]:
                    self.motion_stats["max_velocity"] = velocity
            except Exception:
                pass
        finally:
            self._release()

    def record_ocr(self, success: bool, words: int, chars: int, duration_ms: float):
        """Record OCR run statistics."""
        self._acquire()
        try:
            self.ocr_stats["runs"] += 1
            self.ocr_stats["total_time_ms"] += float(duration_ms)
            if success:
                self.ocr_stats["successful_runs"] += 1
                self.ocr_stats["total_words"] += int(words)
                self.ocr_stats["total_chars"] += int(chars)
        finally:
            self._release()

    # -------------------------
    # Diagnostics & Stats
    # -------------------------
    def get_stage_names(self) -> list:
        """Return a list of recorded stage names."""
        return list(self.timings.keys())

    def get_stage_stats(self, stage_name: str) -> Optional[Dict[str, float]]:
        """
        Return aggregated stats for a stage:
        {avg_ms, median_ms, p95_ms, samples, errors}
        """
        self._acquire()
        try:
            if stage_name not in self.timings or not self.timings[stage_name]:
                return None
            samples = list(self.timings[stage_name])
            avg = sum(samples) / len(samples)
            median = statistics.median(samples)
            p95 = statistics.quantiles(samples, n=100)[94] if len(samples) >= 2 else samples[-1]
            return {
                "avg_ms": round(avg, 2),
                "median_ms": round(median, 2),
                "p95_ms": round(p95, 2),
                "samples": len(samples),
                "errors": int(self.timing_errors.get(stage_name, 0))
            }
        finally:
            self._release()

    def get_hud_stats(self) -> Dict[str, Any]:
        """
        Returns a pre-formatted, lightweight dictionary for the UI to render.
        Includes FPS, pen state, motion/ocr summaries, and top stage timings.
        """
        self._acquire()
        try:
            avg_fps = round((sum(self.fps_window) / len(self.fps_window)) if self.fps_window else 0.0, 1)

            # Top 3 slowest stages by average
            stage_avgs = []
            for stage, times in self.timings.items():
                if times:
                    stage_avgs.append((stage, sum(times) / len(times)))
            stage_avgs.sort(key=lambda x: x[1], reverse=True)
            top_stages = {s: round(a, 1) for s, a in stage_avgs[:3]}

            total_motion = self.motion_stats.get("total_attempts", 0)
            accept_rate = (self.motion_stats["added"] / total_motion * 100.0) if total_motion > 0 else 100.0
            ocr_success_rate = (self.ocr_stats["successful_runs"] / self.ocr_stats["runs"] * 100.0) if self.ocr_stats["runs"] > 0 else 0.0

            # include some extremes
            return {
                "fps": avg_fps,
                "pen_state": self.pen_state,
                "confidence": round(self.pen_confidence, 2),
                "accept_rate": round(accept_rate, 1),
                "top_stage_ms": top_stages,
                "motion_max_jump": round(self.motion_stats["max_jump"], 2),
                "motion_max_velocity": round(self.motion_stats["max_velocity"], 2),
                "ocr_success_rate": round(ocr_success_rate, 1),
            }
        finally:
            self._release()

    def to_dict(self) -> Dict[str, Any]:
        """Export full monitor state as a JSON-serializable dict."""
        self._acquire()
        try:
            avg_fps = (sum(self.fps_window) / len(self.fps_window)) if self.fps_window else 0.0
            return {
                "session_start": self.session_start,
                "frame_count": self.frame_count,
                "average_fps": round(avg_fps, 2),
                "timings": {k: list(v) for k, v in self.timings.items()},
                "timing_errors": dict(self.timing_errors),
                "pen_state": self.pen_state,
                "pen_confidence": self.pen_confidence,
                "motion_stats": dict(self.motion_stats),
                "ocr_stats": dict(self.ocr_stats),
            }
        finally:
            self._release()

    # -------------------------
    # Persistence
    # -------------------------
    def save_log(self, filepath: str, atomic: bool = True) -> bool:
        """
        Exports full session diagnostics to JSON for offline optimization.
        Returns True on success, False on failure.
        """
        self._acquire()
        try:
            payload = self.to_dict()
            if atomic:
                dirpath = os.path.dirname(os.path.abspath(filepath)) or "."
                try:
                    with tempfile.NamedTemporaryFile("w", delete=False, dir=dirpath, encoding="utf-8") as tmp:
                        json.dump(payload, tmp, indent=2, ensure_ascii=False)
                        tmp.flush()
                        os.fsync(tmp.fileno())
                    os.replace(tmp.name, filepath)
                    return True
                except Exception:
                    try:
                        if 'tmp' in locals() and os.path.exists(tmp.name):
                            os.remove(tmp.name)
                    except Exception:
                        pass
                    return False
            else:
                try:
                    with open(filepath, "w", encoding="utf-8") as f:
                        json.dump(payload, f, indent=2, ensure_ascii=False)
                    return True
                except Exception:
                    return False
        finally:
            self._release()


# -------------------------
# Minimal unit-style assertions / demo
# -------------------------
if __name__ == "__main__":
    # Basic smoke test demonstrating API usage
    pm = PerformanceMonitor(thread_safe=True)
    pm.tick()
    with pm.measure("stage_a"):
        time.sleep(0.005)
    with pm.measure("stage_b"):
        time.sleep(0.002)
    # simulate an exception inside measured block
    try:
        with pm.measure("stage_error"):
            raise ValueError("test")
    except ValueError:
        pass

    pm.record_tracking(True)
    pm.record_tracking(False)
    pm.record_pen("WRITING", 0.92)
    pm.record_motion({"status": "accepted", "distance": 12.3, "velocity": 45.6})
    pm.record_motion({"status": "rejected", "reason": "duplicate", "distance": 0.0})
    pm.record_ocr(True, words=5, chars=23, duration_ms=120.5)

    hud = pm.get_hud_stats()
    assert "fps" in hud and isinstance(hud["fps"], float)
    assert pm.get_stage_stats("stage_a") is not None
    assert pm.get_stage_stats("stage_error")["errors"] >= 1

    # Test save_log (writes to temp file)
    tmpfile = os.path.join(tempfile.gettempdir(), "pm_test_log.json")
    ok = pm.save_log(tmpfile)
    assert ok and os.path.isfile(tmpfile)
    # cleanup
    try:
        os.remove(tmpfile)
    except Exception:
        pass

    print("PerformanceMonitor basic self-test passed.")
