"""
AirScript AI
Digital Ink Engine

renderer.py

Renders smooth digital ink using
anti-aliased OpenCV drawing.
"""

import cv2
import numpy as np


class InkRenderer:

    def __init__(self,
                 width=1280,
                 height=720):

        self.width = width
        self.height = height

        self.overlay = np.zeros(
            (height, width, 3),
            dtype=np.uint8
        )

        self.color = (0, 255, 0)

    # -------------------------------------------------

    def clear(self):

        self.overlay[:] = 0

    # -------------------------------------------------

    def render(
        self,
        curve,
        widths,
        color=None,
    ):
        """
        Draw a complete curve.

        Parameters
        ----------
        curve : list[(x,y)]

        widths : list[int]
        """

        if color is None:
            color = self.color

        if len(curve) < 2:
            return

        if len(widths) != len(curve):

            widths = [3] * len(curve)

        for i in range(1, len(curve)):

            p1 = curve[i - 1]

            p2 = curve[i]

            thickness = widths[i]

            cv2.line(

                self.overlay,

                p1,

                p2,

                color,

                thickness,

                cv2.LINE_AA,
            )

    # -------------------------------------------------

    def blend(
        self,
        frame,
        alpha=1.0,
    ):

        return cv2.addWeighted(
            frame,
            1.0,
            self.overlay,
            alpha,
            0,
        )

    # -------------------------------------------------

    def set_color(
        self,
        color,
    ):

        self.color = color

    # -------------------------------------------------

    def get_overlay(self):

        return self.overlay