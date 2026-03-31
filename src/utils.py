"""
Luxray Vision — Utility functions
Perspective transform helpers and result persistence.
"""

import csv
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Perspective transform helpers
# ---------------------------------------------------------------------------

def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Return the four corner points in a consistent order:
        [top-left, top-right, bottom-right, bottom-left]

    This canonical order is required by cv2.getPerspectiveTransform so that
    the resulting warp always produces an upright rectangle.
    """
    rect = np.zeros((4, 2), dtype="float32")
    pts = pts.astype("float32")

    # Top-left  → smallest x+y sum
    # Bottom-right → largest  x+y sum
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    # Top-right    → smallest x-y difference (small x, large y gives small diff)
    # Bottom-left  → largest  x-y difference
    diff = np.diff(pts, axis=1).ravel()
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """
    Apply a perspective (bird's-eye) transform to *image* using the four
    corner coordinates *pts*.  The output dimensions are derived from the
    distance between the input corners so no stretching occurs.
    """
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    # Measure width of the bottom and top edges, take the larger value
    width_bottom = np.linalg.norm(br - bl)
    width_top    = np.linalg.norm(tr - tl)
    max_width    = max(int(width_bottom), int(width_top))

    # Measure height of the left and right edges, take the larger value
    height_left  = np.linalg.norm(tl - bl)
    height_right = np.linalg.norm(tr - br)
    max_height   = max(int(height_left), int(height_right))

    # Destination rectangle (top-down view)
    dst = np.array(
        [[0, 0], [max_width - 1, 0],
         [max_width - 1, max_height - 1], [0, max_height - 1]],
        dtype="float32",
    )

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (max_width, max_height))
    return warped


# ---------------------------------------------------------------------------
# Result persistence
# ---------------------------------------------------------------------------

def save_results(results: dict, path: str) -> None:
    """
    Save grading results to *path*.
    Format is inferred from the file extension (.json or .csv).
    Parent directories are created automatically.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ext = Path(path).suffix.lower()

    # Attach a timestamp so every save is traceable
    results_out = dict(results)
    results_out["timestamp"] = datetime.now().isoformat(timespec="seconds")

    if ext == ".json":
        with open(path, "w", encoding="utf-8") as f:
            json.dump(results_out, f, indent=2, ensure_ascii=False)

    elif ext == ".csv":
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["question", "student_answer", "correct_answer", "status"])
            for q_num, detail in results_out.get("details", {}).items():
                writer.writerow([
                    q_num,
                    detail.get("student", ""),
                    detail.get("correct_ans", ""),
                    detail.get("status", ""),
                ])
            writer.writerow([])
            writer.writerow(["score", results_out.get("score", 0)])
            writer.writerow(["correct", results_out.get("correct", 0)])
            writer.writerow(["wrong", results_out.get("wrong", 0)])
            writer.writerow(["blank", results_out.get("blank", 0)])
            writer.writerow(["timestamp", results_out.get("timestamp", "")])

    else:
        raise ValueError(f"Unsupported file format '{ext}'. Use .json or .csv")
