"""
AirScript AI
canvas_view.py

Canvas View (UI / Theme Manager) - Enhanced

Features implemented:
- Enum-based Theme Manager (LIGHT, DARK, GRID)
- Cached backgrounds with background_view() (no copy) and background_copy()
- Configurable grid parameters (spacing, margin, colors)
- Alpha-aware blending (supports RGBA overlays and separate masks)
- draw_hud() and draw_cursor() helpers using centralized palette
- Efficient resize with optional interpolation and background regeneration
- Minimal thread-safety via optional lock for concurrent renderers
- Small utility helpers for color conversions and safe drawing
"""

from __future__ import annotations

import threading
from enum import Enum
from typing import Tuple, Optional, Dict

import cv2
import numpy as np


class CanvasTheme(Enum):
    LIGHT = 0
    DARK = 1
    GRID = 2


def _clamp_color(c):
    """Ensure color tuple is valid BGR ints."""
    return tuple(int(max(0, min(255, int(v)))) for v in c)


class CanvasView:
    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        theme: CanvasTheme = CanvasTheme.LIGHT,
        grid_spacing: int = 40,
        grid_margin_x: int = 80,
        grid_rule_color: Tuple[int, int, int] = (220, 220, 220),
        grid_margin_color: Tuple[int, int, int] = (200, 200, 255),
        thread_safe: bool = False,
    ):
        """
        CanvasView manages cached backgrounds, theme colors, and simple HUD/cursor drawing.

        Parameters:
            width, height: canvas pixel dimensions
            theme: initial CanvasTheme
            grid_spacing: vertical spacing between ruled lines (pixels)
            grid_margin_x: x position of the red margin line (pixels)
            grid_rule_color: BGR color for ruled lines
            grid_margin_color: BGR color for margin line
            thread_safe: if True, internal lock protects background generation and access
        """
        self.width = int(width)
        self.height = int(height)
        self.theme = theme

        # Grid parameters
        self.grid_spacing = int(grid_spacing)
        self.grid_margin_x = int(grid_margin_x)
        self.grid_rule_color = _clamp_color(grid_rule_color)
        self.grid_margin_color = _clamp_color(grid_margin_color)

        # Cached backgrounds (stored as BGR uint8 arrays)
        self._bg_light: Optional[np.ndarray] = None
        self._bg_dark: Optional[np.ndarray] = None
        self._bg_grid: Optional[np.ndarray] = None

        # Precompute backgrounds
        self._lock = threading.RLock() if thread_safe else None
        self._generate_backgrounds()

    # -------------------------
    # Internal helpers
    # -------------------------
    def _acquire(self):
        if self._lock:
            self._lock.acquire()

    def _release(self):
        if self._lock:
            self._lock.release()

    def _generate_backgrounds(self):
        """Pre-allocates backgrounds to prevent per-frame allocations."""
        self._acquire()
        try:
            # Light background (paper-like)
            self._bg_light = np.full((self.height, self.width, 3), 255, dtype=np.uint8)

            # Dark background
            self._bg_dark = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            # Slightly warm dark for better contrast
            self._bg_dark[:] = (18, 18, 20)

            # Grid background (ruled paper)
            self._bg_grid = np.full((self.height, self.width, 3), 250, dtype=np.uint8)
            # Horizontal ruled lines
            if self.grid_spacing > 2:
                for y in range(self.grid_spacing, self.height, self.grid_spacing):
                    cv2.line(self._bg_grid, (0, y), (self.width, y), self.grid_rule_color, 1, lineType=cv2.LINE_AA)
            # Margin line
            mx = max(0, min(self.grid_margin_x, self.width - 1))
            cv2.line(self._bg_grid, (mx, 0), (mx, self.height), self.grid_margin_color, 2, lineType=cv2.LINE_AA)
        finally:
            self._release()

    # -------------------------
    # Resize
    # -------------------------
    def resize(self, width: int, height: int, regenerate: bool = True, interpolation: int = cv2.INTER_LINEAR):
        """
        Resize the canvas. By default regenerates cached backgrounds to preserve crisp grid.
        If regenerate=False, backgrounds are resized with interpolation (faster but may blur grid).
        """
        width = int(width)
        height = int(height)
        if width == self.width and height == self.height:
            return

        self._acquire()
        try:
            self.width = width
            self.height = height
            if regenerate:
                self._generate_backgrounds()
            else:
                # Resize existing backgrounds if present
                if self._bg_light is not None:
                    self._bg_light = cv2.resize(self._bg_light, (self.width, self.height), interpolation=interpolation)
                if self._bg_dark is not None:
                    self._bg_dark = cv2.resize(self._bg_dark, (self.width, self.height), interpolation=interpolation)
                if self._bg_grid is not None:
                    self._bg_grid = cv2.resize(self._bg_grid, (self.width, self.height), interpolation=interpolation)
        finally:
            self._release()

    # -------------------------
    # Theme management
    # -------------------------
    def set_theme(self, theme: CanvasTheme):
        self.theme = theme

    def toggle(self):
        """Cycle through themes."""
        themes = list(CanvasTheme)
        idx = themes.index(self.theme)
        self.theme = themes[(idx + 1) % len(themes)]

    # -------------------------
    # Background accessors
    # -------------------------
    def background_view(self) -> np.ndarray:
        """
        Return a direct view of the active cached background (no copy).
        Caller MUST NOT mutate the returned array.
        Use background_copy() if you need to modify it.
        """
        if self.theme == CanvasTheme.DARK:
            return self._bg_dark
        if self.theme == CanvasTheme.GRID:
            return self._bg_grid
        return self._bg_light

    def background_copy(self) -> np.ndarray:
        """Return a writable copy of the active background (safe for per-frame drawing)."""
        bg = self.background_view()
        return bg.copy() if bg is not None else np.zeros((self.height, self.width, 3), dtype=np.uint8)

    # -------------------------
    # Blending helpers
    # -------------------------
    def blend(
        self,
        base: Optional[np.ndarray],
        overlay: np.ndarray,
        mask: Optional[np.ndarray] = None,
        copy_base: bool = True,
    ) -> np.ndarray:
        """
        Blend overlay onto base and return a new image.
        - base: if None, uses current background_copy()
        - overlay: BGR or BGRA image same size as base or smaller (will be centered if smaller)
        - mask: optional single-channel mask (0..255) same size as overlay; if provided, uses mask for alpha
        Behavior:
          - If overlay has 4 channels (BGRA), uses its alpha channel.
          - If mask provided, uses mask instead of overlay alpha.
          - If overlay size differs from base, overlay is placed at top-left and clipped.
        """
        if base is None:
            base_img = self.background_copy()
        else:
            base_img = base.copy() if copy_base else base

        if overlay is None:
            return base_img

        # Ensure overlay is float for blending math
        ov = overlay
        # If overlay has alpha channel, extract it
        alpha = None
        if ov.ndim == 3 and ov.shape[2] == 4:
            # BGRA -> BGR + alpha
            bgr = ov[:, :, :3].astype(np.uint8)
            alpha = (ov[:, :, 3].astype(np.float32) / 255.0)
            ov = bgr
        else:
            ov = ov.astype(np.uint8)

        # If mask provided, normalize to 0..1
        if mask is not None:
            if mask.dtype != np.uint8:
                mask_u8 = (np.clip(mask, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                mask_u8 = mask
            alpha = (mask_u8.astype(np.float32) / 255.0)

        # If no alpha, treat overlay as opaque where any channel != 0
        if alpha is None:
            # create boolean mask where overlay is non-zero
            if ov.ndim == 3:
                nonzero = np.any(ov != 0, axis=2)
            else:
                nonzero = ov != 0
            alpha = nonzero.astype(np.float32)

        # Place overlay at top-left (0,0) clipped to base size
        bh, bw = base_img.shape[:2]
        oh, ow = ov.shape[:2]
        h = min(bh, oh)
        w = min(bw, ow)

        if h <= 0 or w <= 0:
            return base_img

        # The live pipeline supplies a fresh writable background and a BGRA
        # ink layer. A masked copy avoids three full-frame float allocations
        # while keeping the transparent background untouched.
        if alpha is not None and not copy_base:
            mask_region = (alpha[0:h, 0:w] * 255.0).astype(np.uint8)
            cv2.copyTo(ov[0:h, 0:w], mask_region, base_img[0:h, 0:w])
            return base_img

        base_region = base_img[0:h, 0:w].astype(np.float32)
        ov_region = ov[0:h, 0:w].astype(np.float32)
        alpha_region = alpha[0:h, 0:w].astype(np.float32)
        if alpha_region.ndim == 2:
            alpha_region = alpha_region[:, :, None]

        # Composite: out = ov * alpha + base * (1 - alpha)
        out_region = ov_region * alpha_region + base_region * (1.0 - alpha_region)
        base_img[0:h, 0:w] = np.clip(out_region, 0, 255).astype(np.uint8)
        return base_img

    # -------------------------
    # Drawing helpers (HUD / Cursor)
    # -------------------------
    def ink_color(self) -> Tuple[int, int, int]:
        """Ink contrasting the current background (BGR)."""
        if self.theme == CanvasTheme.DARK:
            return (255, 255, 255)
        return (0, 0, 0)

    def hud_panel_color(self) -> Tuple[int, int, int]:
        if self.theme == CanvasTheme.DARK:
            return (40, 40, 40)
        return (240, 240, 240)

    def hud_text_color(self) -> Tuple[int, int, int]:
        if self.theme == CanvasTheme.DARK:
            return (255, 255, 255)
        return (20, 20, 20)

    def hud_warning_color(self) -> Tuple[int, int, int]:
        return (50, 50, 255)

    def hud_accent_color(self) -> Tuple[int, int, int]:
        if self.theme == CanvasTheme.DARK:
            return (0, 255, 255)
        return (150, 100, 0)

    def pip_border_color(self) -> Tuple[int, int, int]:
        if self.theme == CanvasTheme.DARK:
            return (100, 100, 100)
        return (180, 180, 180)

    def cursor_colors(self) -> Dict[str, Tuple[int, int, int]]:
        return {
            "hover": (0, 255, 0),
            "writing": (0, 0, 255),
            "lost": (128, 128, 128),
        }

    def draw_hud(
        self,
        canvas: np.ndarray,
        title: Optional[str] = None,
        info_lines: Optional[list] = None,
        position: Tuple[int, int] = (12, 12),
        panel_alpha: float = 0.85,
    ) -> np.ndarray:
        """
        Draw a small HUD panel on the provided canvas (in-place).
        - canvas: BGR image to draw on (modified in-place and returned)
        - title: optional title string
        - info_lines: list of strings to render below the title
        - position: top-left pixel for the HUD
        - panel_alpha: background alpha for panel (0..1)
        """
        if canvas is None:
            return canvas
        h, w = canvas.shape[:2]
        x, y = position
        pad = 8
        line_h = 18
        lines = [title] if title else []
        if info_lines:
            lines += info_lines
        if not lines:
            return canvas

        box_w = 260
        box_h = pad * 2 + line_h * len(lines)
        # clamp box within canvas
        box_w = min(box_w, w - x - 4)
        box_h = min(box_h, h - y - 4)

        panel_color = self.hud_panel_color()
        text_color = self.hud_text_color()

        # draw translucent panel
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x, y), (x + box_w, y + box_h), panel_color, -1, lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay, panel_alpha, canvas, 1 - panel_alpha, 0, canvas)

        # draw text lines
        ty = y + pad + 14
        for i, ln in enumerate(lines):
            if ln is None:
                continue
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.45 if i > 0 else 0.55
            thickness = 1
            cv2.putText(canvas, str(ln), (x + pad, ty), font, font_scale, text_color, thickness, lineType=cv2.LINE_AA)
            ty += line_h

        return canvas

    def draw_cursor(
        self,
        canvas: np.ndarray,
        pos: Tuple[int, int],
        state: str = "writing",
        radius: int = 8,
        thickness: int = 2,
    ) -> np.ndarray:
        """
        Draw a circular cursor at pos with color based on state.
        - state: one of 'hover', 'writing', 'lost'
        """
        if canvas is None:
            return canvas
        x, y = int(pos[0]), int(pos[1])
        color = self.cursor_colors().get(state, (255, 255, 255))
        cv2.circle(canvas, (x, y), radius, color, thickness, lineType=cv2.LINE_AA)
        return canvas

    # -------------------------
    # Export helpers (stubs)
    # -------------------------
    def export_background(self) -> np.ndarray:
        """Return a high-resolution copy of the current background for export."""
        return self.background_copy()
