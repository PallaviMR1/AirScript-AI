import cv2

from models.stroke import Stroke
from engines.digital_ink.engine import DigitalInkEngine


def main():

    # Create a sample stroke
    stroke = Stroke(id=1)

    # Simulate handwriting
    points = [
        (100, 300),
        (130, 280),
        (170, 250),
        (220, 220),
        (280, 210),
        (340, 230),
        (390, 270),
        (430, 330),
        (470, 390),
        (520, 430),
    ]

    for x, y in points:
        stroke.add_point(x, y)

    stroke.finish()

    # Create Digital Ink Engine
    engine = DigitalInkEngine(
        width=800,
        height=600,
    )

    # Render stroke
    overlay = engine.render_all(
        [stroke]
    )

    # Display
    cv2.imshow("Digital Ink Test", overlay)

    print("Press any key to close...")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()