"""
AirScript AI
Digital Ink Engine

Coordinates the complete digital ink pipeline.

Pipeline:
Raw Stroke
    ↓
Spatial Resampler
    ↓
Catmull-Rom Spline
    ↓
Velocity Brush
    ↓
Ink Renderer
"""

from engines.digital_ink.resampler import SpatialResampler
from engines.digital_ink.spline import CatmullRomSpline
from engines.digital_ink.brush import VelocityBrush
from engines.digital_ink.renderer import InkRenderer
from engines.digital_ink.point_filter import OneEuroFilter


class DigitalInkEngine:

    def __init__(
        self,
        width=1280,
        height=720,
    ):

        self.resampler = SpatialResampler(
            spacing=5
        )

        self.spline = CatmullRomSpline(
            samples_per_segment=10
        )

        self.brush = VelocityBrush(
            min_width=2,
            max_width=8,
            max_velocity=40,
        )

        self.renderer = InkRenderer(
            width=width,
            height=height,
        )

        # Compatibility API for callers that smooth points before building a
        # stroke (for example the lightweight filter smoke test).
        self.point_filter = OneEuroFilter()

    def smooth_point(self, x, y):
        """Return a smoothed integer point using the engine's input filter."""
        return self.point_filter.filter(x, y)

    # ---------------------------------------------------------

    def process_stroke(self, stroke):
        """
        Converts a raw stroke into
        smooth digital ink.

        Returns
        -------
        tuple:
            curve,
            widths
        """

        if stroke is None:
            return [], []

        if len(stroke.points) < 2:
            return [], []

        # Stage 1
        resampled = self.resampler.resample(
            stroke.points
        )

        # Stage 2
        curve = self.spline.interpolate(
            resampled
        )

        # Stage 3
        widths = self.brush.compute_widths(
            curve
        )

        return curve, widths

    # ---------------------------------------------------------

    def render_stroke(
        self,
        stroke,
        color=None,
    ):

        curve, widths = self.process_stroke(
            stroke
        )

        if len(curve) == 0:
            return

        self.renderer.render(
            curve,
            widths,
            color=color,
        )

    # ---------------------------------------------------------

    def render_all(
        self,
        completed_strokes,
        live_stroke=None,
    ):
        """
        Renders every completed stroke
        and the currently active stroke.
        """

        self.renderer.clear()

        for stroke in completed_strokes:

            self.render_stroke(
                stroke
            )

        if live_stroke is not None:

            self.render_stroke(
                live_stroke
            )

        return self.renderer.get_overlay()

    # ---------------------------------------------------------

    def blend(
        self,
        frame,
        alpha=1.0,
    ):

        return self.renderer.blend(
            frame,
            alpha,
        )

    # ---------------------------------------------------------

    def clear(self):

        self.renderer.clear()
        self.point_filter.reset()

    # ---------------------------------------------------------

    def set_color(
        self,
        color,
    ):

        self.renderer.set_color(
            color
        )
