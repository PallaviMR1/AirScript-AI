"""
AirScript AI

Image Preprocessor

Enhances handwritten images before OCR.
"""

import cv2
import numpy as np


class ImagePreprocessor:

    def __init__(self):

        pass

    # ------------------------------------------------

    def preprocess(self, image):

        if image is None:
            return None

        # Convert to grayscale
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )

        # Reduce noise
        gray = cv2.GaussianBlur(
            gray,
            (3, 3),
            0,
        )

        # Increase contrast
        gray = cv2.equalizeHist(
            gray,
        )

        # Adaptive threshold
        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2,
        )

        # OCR prefers black text on white background
        binary = cv2.bitwise_not(
            binary,
        )

        # Small morphological cleanup
        kernel = np.ones(
            (2, 2),
            np.uint8,
        )

        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            kernel,
        )

        return binary

    # ------------------------------------------------

    def preprocess_file(
        self,
        image_path,
    ):

        image = cv2.imread(
            image_path,
        )

        if image is None:
            return None

        return self.preprocess(
            image,
        )

    # ------------------------------------------------

    def save_preprocessed(
        self,
        input_path,
        output_path,
    ):

        processed = self.preprocess_file(
            input_path,
        )

        if processed is None:
            return False

        cv2.imwrite(
            output_path,
            processed,
        )

        return True