import cv2


class CursorRenderer:
    """
    Professional writing cursor for AirScript AI.
    """

    def __init__(self):

        # Cursor settings
        self.pen_offset = 10      # Reduced from 18
        self.radius = 12
        self.crosshair = 18

    # ---------------------------------------------------

    def draw(
        self,
        frame,
        x,
        y,
        writing=False,
    ):

        x = int(x)
        y = int(y + self.pen_offset)

        if writing:
            color = (0, 0, 255)       # Red
            label = "WRITING"
        else:
            color = (0, 255, 0)       # Green
            label = "READY"

        # ----------------------------
        # Crosshair
        # ----------------------------

        cv2.line(
            frame,
            (x - self.crosshair, y),
            (x - 8, y),
            color,
            2,
            cv2.LINE_AA,
        )

        cv2.line(
            frame,
            (x + 8, y),
            (x + self.crosshair, y),
            color,
            2,
            cv2.LINE_AA,
        )

        cv2.line(
            frame,
            (x, y - self.crosshair),
            (x, y - 8),
            color,
            2,
            cv2.LINE_AA,
        )

        cv2.line(
            frame,
            (x, y + 8),
            (x, y + self.crosshair),
            color,
            2,
            cv2.LINE_AA,
        )

        # ----------------------------
        # Outer Ring
        # ----------------------------

        cv2.circle(
            frame,
            (x, y),
            self.radius,
            color,
            2,
            cv2.LINE_AA,
        )

        # ----------------------------
        # Center Dot
        # ----------------------------

        cv2.circle(
            frame,
            (x, y),
            4,
            color,
            -1,
            cv2.LINE_AA,
        )

        # ----------------------------
        # Pen Tip Indicator
        # ----------------------------

        cv2.circle(
            frame,
            (x, y + 6),
            2,
            (255, 255, 255),
            -1,
            cv2.LINE_AA,
        )

        # ----------------------------
        # Status Text
        # ----------------------------

        cv2.putText(
            frame,
            label,
            (x + 22, y - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

        return frame