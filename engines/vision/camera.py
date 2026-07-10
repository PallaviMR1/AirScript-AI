"""
AirScript AI
Camera Engine (Enhanced & Pipeline-Ready)

High-performance, low-latency webcam helper with robust self-healing and precise timestamps.

Upgrades:
- Pipeline API compatibility (read() returns frame only, no tuples)
- Camera Warm-up (discards first 10 frames to let sensor auto-expose)
- Best-effort Auto-Focus locking to prevent focus hunting
- Automatic camera detection across indices (0..N)
- Low-latency buffer configuration (BUFFERSIZE = 1) 
- Windows DirectShow optimization when available
- Requested vs actual resolution/FPS reporting
- Frame validation and timestamping (perf_counter)
- Self-healing reconnect with exponential backoff
"""

from __future__ import annotations

import cv2
import time
import platform
import threading
import numpy as np
from typing import Optional, Callable, List


class Camera:
    def __init__(
        self,
        camera_index: Optional[int] = None,
        width: int = 1280,
        height: int = 720,
        fps: int = 60,
        indices_to_try: Optional[List[int]] = None,
        backend_preference: Optional[int] = None,
        reconnect_attempts: int = 3,
        reconnect_backoff: float = 0.2,
        logger: Optional[Callable[[str], None]] = None,
    ):
        """
        camera_index: preferred camera index or None to auto-scan
        width/height/fps: requested capture parameters
        indices_to_try: explicit list of indices to try when camera_index is None
        backend_preference: OpenCV backend constant (e.g., cv2.CAP_DSHOW) or None to auto-select
        reconnect_attempts: number of attempts to auto-reconnect on failure
        reconnect_backoff: base backoff seconds between reconnect attempts (exponential)
        logger: optional callable(str) for debug/info messages
        """
        self.requested_index = camera_index
        self.requested_width = int(width)
        self.requested_height = int(height)
        self.requested_fps = int(fps)

        self.indices_to_try = indices_to_try if indices_to_try is not None else [0, 1, 2, 3]
        if camera_index is not None and camera_index not in self.indices_to_try:
            self.indices_to_try.insert(0, camera_index)

        # Backend selection
        if backend_preference is not None:
            self.backend = backend_preference
        else:
            self.backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY

        # Internal capture object
        self.cap: Optional[cv2.VideoCapture] = None
        self.active_index: int = -1

        # Verified hardware capabilities (readback)
        self.actual_width: int = 0
        self.actual_height: int = 0
        self.actual_fps: float = 0.0

        # Last frame timestamp (perf_counter)
        self.last_frame_time: float = 0.0

        # Reconnect policy
        self.reconnect_attempts = max(0, int(reconnect_attempts))
        self.reconnect_backoff = float(reconnect_backoff)

        # Thread-safety for start/stop/read
        self._lock = threading.RLock()

        # Logger
        self._log = logger if logger is not None else (lambda s: None)

        # Internal state
        self._is_started = False

    # -------------------------
    # Start / Configure
    # -------------------------
    def start(self) -> bool:
        """
        Initialize the camera. Tries configured indices and backends.
        Returns True on success, raises RuntimeError on failure.
        """
        with self._lock:
            if self._is_started and self.cap is not None and self.cap.isOpened():
                self._log("Camera already started")
                return True

            self._is_started = False
            last_exc = None
            tried = []
            
            # Try each index with preferred backend, fallback to CAP_ANY if needed
            for idx in self.indices_to_try:
                tried.append(idx)
                try:
                    self._log(f"Attempting to open camera index {idx} with backend {self.backend}")
                    cap = cv2.VideoCapture(idx, self.backend)
                    
                    # If backend failed to open, try generic backend
                    if not cap.isOpened() and self.backend != cv2.CAP_ANY:
                        self._log(f"Backend {self.backend} failed for index {idx}, trying CAP_ANY")
                        cap = cv2.VideoCapture(idx, cv2.CAP_ANY)

                    if not cap.isOpened():
                        self._log(f"Index {idx} not available")
                        cap.release()
                        continue

                    # Assign and configure
                    self.cap = cap
                    self.active_index = idx
                    self._configure_camera()
                    
                    # --- Camera Warm-up ---
                    # Discard the first few frames so auto-exposure/white-balance can settle
                    self._log("Warming up camera sensor...")
                    for _ in range(10):
                        self.cap.read()
                        
                    self._is_started = True
                    self._log(f"Camera initialized on index {idx} ({self.actual_width}x{self.actual_height} @ {self.actual_fps:.1f} FPS)")
                    return True
                    
                except Exception as e:
                    last_exc = e
                    self._log(f"Exception while opening camera index {idx}: {e}")
                    try:
                        if 'cap' in locals() and cap is not None:
                            cap.release()
                    except Exception:
                        pass
                    continue

            # If we reach here, no camera opened
            raise RuntimeError(f"Could not open any camera indices {tried}. Last error: {last_exc}")

    def _configure_camera(self):
        """
        Apply requested settings and read back actual values.
        Uses best-effort approach; some drivers ignore settings.
        """
        if self.cap is None:
            return

        # Try to set low-latency buffer size (may not be supported on all platforms)
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        # Request resolution, FPS, and lock auto-focus
        try:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.requested_width))
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.requested_height))
            self.cap.set(cv2.CAP_PROP_FPS, float(self.requested_fps))
            
            # Best effort to disable auto-focus (prevents focus hunting ruining MediaPipe tracking)
            self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        except Exception:
            pass

        # Read back actual settings
        try:
            self.actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            self.actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            # Some drivers return 0 for FPS; handle gracefully
            fps_val = self.cap.get(cv2.CAP_PROP_FPS)
            self.actual_fps = float(fps_val) if fps_val and fps_val > 0 else float(self.requested_fps)
        except Exception:
            self.actual_width = self.requested_width
            self.actual_height = self.requested_height
            self.actual_fps = float(self.requested_fps)

    # -------------------------
    # Read frames
    # -------------------------
    def read(self) -> Optional[np.ndarray]:
        """
        Read a single frame with retries and auto-reconnect.
        Returns the frame (ndarray) or None on failure. 
        (Timestamp is stored internally and accessible via get_frame_timestamp).
        """
        with self._lock:
            if self.cap is None or not self.cap.isOpened():
                self._log("Capture not open, attempting reconnect")
                if not self.reconnect():
                    self._log("Reconnect failed")
                    return None

            # Try to read with a couple of quick retries
            for attempt in range(2):
                success, frame = self.cap.read()
                if success and frame is not None and frame.size > 0:
                    self.last_frame_time = time.perf_counter()
                    return frame
                # small sleep to allow camera buffer to stabilize
                time.sleep(0.01)

            # If failed, attempt self-heal
            self._log("Frame read failed, attempting self-heal")
            if self.reconnect():
                success, frame = self.cap.read()
                if success and frame is not None and frame.size > 0:
                    self.last_frame_time = time.perf_counter()
                    return frame

            self._log("Frame read unrecoverable")
            return None

    def read_with_timeout(self, timeout: float = 0.5) -> Optional[np.ndarray]:
        """
        Attempt to read a frame within a timeout window (seconds).
        Polls read() until timeout expires.
        """
        deadline = time.perf_counter() + float(timeout)
        while time.perf_counter() < deadline:
            res = self.read()
            if res is not None:
                return res
            time.sleep(0.005)
        return None

    # -------------------------
    # Reconnect / Self-heal
    # -------------------------
    def reconnect(self) -> bool:
        """
        Attempt to reconnect the camera using configured policy.
        Returns True on success.
        """
        with self._lock:
            self._log("Attempting camera reconnect")
            # Release existing capture if any
            try:
                if self.cap is not None:
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
            except Exception:
                pass

            # Try to start again with backoff
            attempt = 0
            while attempt < self.reconnect_attempts:
                try:
                    attempt += 1
                    self._log(f"Reconnect attempt {attempt}/{self.reconnect_attempts}")
                    success = self.start()
                    if success:
                        self._log("Reconnect successful")
                        return True
                except Exception as e:
                    self._log(f"Reconnect attempt {attempt} failed: {e}")
                # exponential backoff
                time.sleep(self.reconnect_backoff * (2 ** (attempt - 1)))
            self._log("All reconnect attempts failed")
            return False

    # -------------------------
    # Utilities & properties
    # -------------------------
    def stop(self):
        """Release camera resources and close windows. Idempotent."""
        with self._lock:
            try:
                if self.cap is not None:
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
                self._is_started = False
            finally:
                pass

    def is_opened(self) -> bool:
        with self._lock:
            return self.cap is not None and self.cap.isOpened()

    def get_actual_settings(self) -> tuple[int, int, float]:
        """Return (width, height, fps) as read from the device."""
        with self._lock:
            return (self.actual_width, self.actual_height, float(self.actual_fps))

    def set_exposure(self, value: float) -> bool:
        """
        Attempt to set camera exposure. Returns True if the property was set (best-effort).
        Note: Many drivers ignore this call.
        """
        with self._lock:
            if self.cap is None:
                return False
            try:
                return bool(self.cap.set(cv2.CAP_PROP_EXPOSURE, float(value)))
            except Exception:
                return False

    def get_frame_timestamp(self) -> float:
        """Return the timestamp of the last successfully read frame (perf_counter)."""
        return float(self.last_frame_time)

    # -------------------------
    # Context manager
    # -------------------------
    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()