"""
Luxray Vision — Sheet Detector
Locates the rectangular exam sheet in a camera frame and applies a
perspective transform to obtain a top-down, undistorted view.

Pipeline
--------
1. Grayscale + GaussianBlur  — removes high-frequency noise
2. Canny edge detection       — highlights strong edges (sheet borders)
3. Dilation                   — closes small gaps in the edge map
4. Contour extraction         — finds all closed regions
5. Quadrilateral filter       — keeps only 4-vertex, large-enough contours
6. Perspective transform      — rectifies the detected sheet
"""

import cv2
import numpy as np
from typing import Optional, Tuple

from .config import Config
from .utils import four_point_transform, order_points


class SheetDetector:
    def __init__(self, config: Config) -> None:
        self.cfg = config

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(
        self, image: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Detect the exam sheet inside *image*.

        Returns
        -------
        warped : np.ndarray | None
            The perspective-corrected BGR image of the sheet, resized to
            (cfg.warp_width × cfg.warp_height), or None if no sheet found.
        corners : np.ndarray | None
            The 4 corner points (shape 4×1×2) in the original image space,
            suitable for cv2.drawContours, or None if no sheet found.
        """
        edged = self._build_edge_map(image)
        quad  = self._find_largest_quad(edged)

        if quad is None:
            return None, None

        pts    = quad.reshape(4, 2).astype(np.float32)
        warped = four_point_transform(image, pts)

        # Resize to a canonical size so downstream code sees consistent dims
        warped = cv2.resize(warped, (self.cfg.warp_width, self.cfg.warp_height))

        return warped, quad

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_edge_map(self, image: np.ndarray) -> np.ndarray:
        """Convert to grayscale, blur, detect edges, then dilate."""
        gray    = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged   = cv2.Canny(blurred, 50, 150)

        # Dilation closes small gaps so contours form closed rings
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edged  = cv2.dilate(edged, kernel, iterations=2)
        return edged

    def _find_largest_quad(
        self, edged: np.ndarray
    ) -> Optional[np.ndarray]:
        """
        Among all contours, return the largest 4-vertex polygon that:
          - has area ≥ min_sheet_area
          - approximates to exactly 4 corners
        """
        contours, _ = cv2.findContours(
            edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        # Largest contours first — the sheet should be prominent
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        for cnt in contours[:8]:
            area = cv2.contourArea(cnt)
            if area < self.cfg.min_sheet_area:
                break  # All remaining contours are smaller; stop early

            # Douglas-Peucker approximation: epsilon = 2% of perimeter
            peri  = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

            if len(approx) == 4:
                # Confirm the shape is convex (rules out folded / crumpled sheets)
                if cv2.isContourConvex(approx):
                    return approx

        return None
