"""
AirScript AI
Canvas Manager (patched)

Improvements applied:
- Optional thread-safety (thread_safe flag + RLock)
- add_stroke(..., finalize=False) returns bool and optionally finalizes stroke
- Robust _expand_bbox using Stroke.bounding_box.is_valid()
- O(1) undo/redo-friendly bbox snapshots via _bbox_history
- Schema versioning in serialization (schema_version)
- Atomic save_json (temp file + os.replace) with UTF-8 encoding and error handling
- Safe load_json with validation and graceful handling of malformed strokes
- Minor API ergonomics: undo/redo return dict with stroke and stats
- get_stats includes last_action_time and schema_version
"""

from __future__ import annotations

import os
import time
import json
import tempfile
import threading
from typing import List, Optional, Tuple, Dict, Any

from models.stroke import Stroke, BoundingBox


_SCHEMA_VERSION = 1


class CanvasManager:
    def __init__(self, thread_safe: bool = False):
        # Core document state
        self.strokes: List[Stroke] = []
        self.redo_stack: List[Stroke] = []

        # Rendering Optimization
        self.is_dirty: bool = False

        # Document Metadata
        self.created_at: float = time.time()
        self.modified_at: float = self.created_at
        self._last_action_time: Optional[float] = None

        # Cached Statistics
        self._total_points: int = 0
        self._min_x: float = float('inf')
        self._min_y: float = float('inf')
        self._max_x: float = float('-inf')
        self._max_y: float = float('-inf')

        # BBox history snapshots for O(1) undo of bbox
        # Each entry is a tuple (min_x, min_y, max_x, max_y) representing the global bbox AFTER the corresponding stroke was added.
        self._bbox_history: List[Tuple[float, float, float, float]] = []

        # Thread safety
        self._lock = threading.RLock() if thread_safe else None

    # -------------------------
    # Internal helpers
    # -------------------------
    def _acquire(self):
        if self._lock:
            self._lock.acquire()

    def _release(self):
        if self._lock:
            self._lock.release()

    def _mark_changed(self):
        """Sets the dirty flag and updates modification time."""
        self.is_dirty = True
        self.modified_at = time.time()
        self._last_action_time = self.modified_at

    def mark_clean(self):
        """Called by the renderer after committing changes to the visual layer."""
        self.is_dirty = False

    def _expand_bbox(self, stroke: Stroke):
        """
        Expands the global bounding box with a new stroke's geometry.
        Uses Stroke.bounding_box if valid.
        """
        if stroke is None:
            return

        bbox = getattr(stroke, "bounding_box", None)
        # Accept either BoundingBox instance or dict-like with min_x etc.
        if isinstance(bbox, BoundingBox):
            if not bbox.is_valid():
                return
            sx_min, sy_min, sx_max, sy_max = bbox.min_x, bbox.min_y, bbox.max_x, bbox.max_y
        elif isinstance(bbox, dict):
            # tolerant access for older formats
            sx_min = float(bbox.get("min_x", float('inf')))
            sy_min = float(bbox.get("min_y", float('inf')))
            sx_max = float(bbox.get("max_x", float('-inf')))
            sy_max = float(bbox.get("max_y", float('-inf')))
            if sx_min == float('inf') or sy_min == float('inf'):
                return
        else:
            return

        if sx_min < self._min_x:
            self._min_x = float(sx_min)
        if sy_min < self._min_y:
            self._min_y = float(sy_min)
        if sx_max > self._max_x:
            self._max_x = float(sx_max)
        if sy_max > self._max_y:
            self._max_y = float(sy_max)

    def _snapshot_bbox(self):
        """Append current bbox snapshot to history (for undo)."""
        self._bbox_history.append((self._min_x, self._min_y, self._max_x, self._max_y))

    def _pop_bbox_snapshot(self):
        """Pop last snapshot and restore previous snapshot (or reset if none)."""
        if self._bbox_history:
            # remove last snapshot (which corresponds to the state after the stroke being undone)
            self._bbox_history.pop()
        if self._bbox_history:
            self._min_x, self._min_y, self._max_x, self._max_y = self._bbox_history[-1]
        else:
            # reset to empty
            self._min_x, self._min_y = float('inf'), float('inf')
            self._max_x, self._max_y = float('-inf'), float('-inf')

    def _recompute_stats(self):
        """Recalculates points and bounding box from scratch (used after load or full clear)."""
        self._total_points = sum(s.point_count for s in self.strokes)

        # recompute bbox and history
        self._min_x, self._min_y = float('inf'), float('inf')
        self._max_x, self._max_y = float('-inf'), float('-inf')
        self._bbox_history = []
        for s in self.strokes:
            self._expand_bbox(s)
            # snapshot after each stroke
            self._snapshot_bbox()

    # -------------------------
    # Core Operations
    # -------------------------
    def add_stroke(self, stroke: Stroke, finalize: bool = False) -> bool:
        """
        Adds a completed stroke to the document, updating caches.
        If finalize=True, calls stroke.finish() before adding.
        Returns True on success, False if stroke rejected.
        """
        if stroke is None:
            return False

        self._acquire()
        try:
            # Optionally finalize
            if finalize and not getattr(stroke, "is_finished", False):
                try:
                    stroke.finish()
                except Exception:
                    # If finish fails, reject the stroke
                    return False

            # Reject empty or unfinished strokes
            if getattr(stroke, "is_empty", False) or not getattr(stroke, "is_finished", False):
                return False

            # Append stroke
            self.strokes.append(stroke)
            # New action invalidates the redo future
            self.redo_stack.clear()

            # Update point count incrementally
            self._total_points += stroke.point_count

            # Expand bbox and snapshot
            self._expand_bbox(stroke)
            self._snapshot_bbox()

            self._mark_changed()
            return True
        finally:
            self._release()

    def undo(self) -> Optional[Dict[str, Any]]:
        """
        Reverts the last stroke and pushes it to the redo stack.
        Returns a dict with 'stroke' and 'stats' on success, or None if nothing to undo.
        """
        self._acquire()
        try:
            if not self.strokes:
                return None

            stroke = self.strokes.pop()
            self.redo_stack.append(stroke)

            # Update total points
            self._total_points = max(0, self._total_points - stroke.point_count)

            # Restore bbox snapshot
            self._pop_bbox_snapshot()

            self._mark_changed()
            return {"stroke": stroke, "stats": self.get_stats()}
        finally:
            self._release()

    def redo(self) -> Optional[Dict[str, Any]]:
        """
        Restores the last undone stroke.
        Returns a dict with 'stroke' and 'stats' on success, or None if nothing to redo.
        """
        self._acquire()
        try:
            if not self.redo_stack:
                return None

            stroke = self.redo_stack.pop()
            self.strokes.append(stroke)

            # Update point count and bbox
            self._total_points += stroke.point_count
            self._expand_bbox(stroke)
            self._snapshot_bbox()

            self._mark_changed()
            return {"stroke": stroke, "stats": self.get_stats()}
        finally:
            self._release()

    def clear(self):
        """Wipes the canvas completely."""
        self._acquire()
        try:
            self.strokes.clear()
            self.redo_stack.clear()
            self._recompute_stats()
            self._mark_changed()
        finally:
            self._release()

    # -------------------------
    # Public Getters & Diagnostics
    # -------------------------
    def get_strokes(self) -> List[Stroke]:
        return list(self.strokes)

    def is_empty(self) -> bool:
        return len(self.strokes) == 0

    def get_content_bbox(self) -> Optional[Tuple[float, float, float, float]]:
        """Returns the exact bounding box of all ink, useful for OCR cropping."""
        if self.is_empty() or self._min_x == float('inf'):
            return None
        return (self._min_x, self._min_y, self._max_x, self._max_y)

    def get_stats(self) -> Dict[str, Any]:
        """Provides rich canvas diagnostics."""
        return {
            "stroke_count": len(self.strokes),
            "point_count": self._total_points,
            "undo_available": len(self.strokes) > 0,
            "redo_available": len(self.redo_stack) > 0,
            "bounding_box": self.get_content_bbox(),
            "created_at": self.created_at,
            "modified_at": self.modified_at,
            "last_action_time": self._last_action_time,
            "schema_version": _SCHEMA_VERSION,
        }

    # -------------------------
    # Serialization
    # -------------------------
    def to_dict(self) -> Dict[str, Any]:
        """Serializes the entire document state with schema version."""
        return {
            "schema_version": _SCHEMA_VERSION,
            "created_at": self.created_at,
            "modified_at": self.modified_at,
            "strokes": [s.to_dict() for s in self.strokes],
            "redo_stack": [s.to_dict() for s in self.redo_stack],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], validate: bool = True) -> 'CanvasManager':
        """
        Reconstructs the document from a dictionary.
        If validate=True, malformed strokes are skipped with best-effort repair.
        """
        canvas = cls()
        try:
            schema = int(data.get("schema_version", 0))
        except Exception:
            schema = 0

        canvas.created_at = float(data.get("created_at", time.time()))
        canvas.modified_at = float(data.get("modified_at", time.time()))

        strokes_data = data.get("strokes", [])
        redo_data = data.get("redo_stack", [])

        loaded_strokes: List[Stroke] = []
        for s in strokes_data:
            try:
                stroke = Stroke.from_dict(s)
                # If validate, ensure stroke has at least one point and is finished
                if validate:
                    if stroke.is_empty:
                        continue
                    if not stroke.is_finished:
                        # attempt to finish
                        try:
                            stroke.finish()
                        except Exception:
                            continue
                loaded_strokes.append(stroke)
            except Exception:
                # skip malformed stroke
                continue

        loaded_redo: List[Stroke] = []
        for s in redo_data:
            try:
                stroke = Stroke.from_dict(s)
                loaded_redo.append(stroke)
            except Exception:
                continue

        canvas.strokes = loaded_strokes
        canvas.redo_stack = loaded_redo

        canvas._recompute_stats()
        canvas.is_dirty = True
        return canvas

    def save_json(self, filepath: str, atomic: bool = True) -> bool:
        """
        Exports the document to a file.
        Returns True on success, False on failure.
        """
        self._acquire()
        try:
            payload = self.to_dict()
            if atomic:
                dirpath = os.path.dirname(os.path.abspath(filepath)) or "."
                try:
                    with tempfile.NamedTemporaryFile("w", delete=False, dir=dirpath, encoding="utf-8") as tmp:
                        json.dump(payload, tmp, ensure_ascii=False)
                        tmp.flush()
                        os.fsync(tmp.fileno())
                    os.replace(tmp.name, filepath)
                except Exception:
                    # cleanup temp file if exists
                    try:
                        if 'tmp' in locals() and os.path.exists(tmp.name):
                            os.remove(tmp.name)
                    except Exception:
                        pass
                    return False
            else:
                try:
                    with open(filepath, "w", encoding="utf-8") as f:
                        json.dump(payload, f, ensure_ascii=False)
                except Exception:
                    return False
            return True
        finally:
            self._release()

    def load_json(self, filepath: str, validate: bool = True) -> bool:
        """
        Loads the document from a file. Returns True on success, False on failure.
        """
        self._acquire()
        try:
            if not os.path.isfile(filepath):
                return False
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                return False

            loaded_canvas = self.from_dict(data, validate=validate)
            # Replace internal state
            self.strokes = loaded_canvas.strokes
            self.redo_stack = loaded_canvas.redo_stack
            self.created_at = loaded_canvas.created_at
            self.modified_at = loaded_canvas.modified_at
            self._recompute_stats()
            self._mark_changed()
            return True
        finally:
            self._release()
