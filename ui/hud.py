import cv2


class HUDRenderer:

    def draw(
        self,
        frame,
        mode,
        fps,
    ):

        cv2.rectangle(
            frame,
            (10, 10),
            (470, 180),
            (35, 35, 35),
            -1,
        )

        cv2.putText(
            frame,
            "AirScript AI",
            (25, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            frame,
            "Gesture : Index Finger Only",
            (25, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )

        cv2.putText(
            frame,
            "Move finger to move cursor",
            (25, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )

        cv2.putText(
            frame,
            "Fold fingers = Stop Writing",
            (25, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )

        cv2.putText(
            frame,
            "C = Clear    Q = Quit",
            (25, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            1,
        )

        color = (0, 255, 0)

        if mode == "WRITING":

            color = (0, 0, 255)

        cv2.putText(
            frame,
            f"Mode : {mode}",
            (930, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
        )

        cv2.putText(
            frame,
            f"FPS : {fps}",
            (930, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )