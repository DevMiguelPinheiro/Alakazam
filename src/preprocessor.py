"""
Luxray Vision — Image Preprocessor
Converts a colour sheet image into a clean binary image optimised for
optical mark recognition (OMR).

Pipeline
--------
1. Grayscale conversion
2. CLAHE               — equalises contrast across the image, normalising
                         uneven lighting (e.g. shadows from the webcam angle)
3. Gaussian blur       — reduces sensor noise before thresholding
4. Adaptive threshold  — converts to binary; adapts to local brightness so
                         that marks on both bright and shadowed regions are
                         correctly captured
5. Morphological close — fills tiny holes inside filled bubbles so the
                         fill-ratio measurement is stable
"""

import cv2
import numpy as np


class ImagePreprocessor:
    """
    Stateless preprocessor — all parameters are set at construction time
    and the same instance can process many images.

    Parameters
    ----------
    block_size : int (odd)
        Neighbourhood size for adaptive thresholding.  Larger = more
        tolerant of gradual illumination changes; smaller = sharper local
        adaptation.  Must be odd.
    c_value : int
        Constant subtracted from the adaptive mean before thresholding.
        A higher value makes the threshold stricter (ignores light marks).
    """

    def __init__(self, block_size: int = 11, c_value: int = 2) -> None:
        if block_size % 2 == 0:
            raise ValueError("block_size must be an odd integer.")
        self.block_size = block_size
        self.c_value    = c_value

    # ------------------------------------------------------------------

    def process(self, image: np.ndarray) -> np.ndarray:
        """
        Run the full preprocessing pipeline on a BGR or grayscale image.

        Returns
        -------
        binary : np.ndarray  (dtype=uint8, single channel)
            Binary image where *white (255)* pixels represent marks/lines
            and *black (0)* pixels represent the background paper.
            (THRESH_BINARY_INV convention)
        """
        gray = self._to_gray(image)
        enhanced = self._equalise(gray)
        blurred  = cv2.GaussianBlur(enhanced, (5, 5), 0)
        binary   = self._threshold(blurred)
        binary   = self._clean(binary)
        return binary

    # ------------------------------------------------------------------
    # Internal steps
    # ------------------------------------------------------------------

    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image  # already grayscale

    @staticmethod
    def _equalise(gray: np.ndarray) -> np.ndarray:
        """
        CLAHE (Contrast Limited Adaptive Histogram Equalisation).
        Normalises brightness locally so that marks are distinguishable
        even when part of the sheet is in shadow.
        """
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    def _threshold(self, gray: np.ndarray) -> np.ndarray:
        """
        Adaptive Gaussian thresholding with THRESH_BINARY_INV:
          - Paper background  → 0   (black)
          - Marks / outlines  → 255 (white)
        """
        return cv2.adaptiveThreshold(
            gray,
            maxValue=255,
            adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            thresholdType=cv2.THRESH_BINARY_INV,
            blockSize=self.block_size,
            C=self.c_value,
        )

    @staticmethod
    def _clean(binary: np.ndarray) -> np.ndarray:
        """
        Morphological CLOSE: dilate then erode with an elliptical kernel.
        Bridges tiny gaps inside filled bubbles so the non-zero pixel count
        accurately reflects how much ink is present.
        """
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
