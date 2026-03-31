"""
Luxray Vision — Configuration

Supports multi-column grid layouts (e.g. two columns of 50 questions each
as seen on Reading/Listening answer sheets with options A B C D).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List


# ---------------------------------------------------------------------------
# Per-column group definition
# ---------------------------------------------------------------------------

@dataclass
class ColumnGroup:
    """
    Defines one rectangular block of questions on the warped sheet.

    All x/y values are *normalised* (0.0–1.0) relative to the warped image.

    Attributes
    ----------
    q_start : first question number in this column (1-based, inclusive)
    q_end   : last  question number in this column (1-based, inclusive)
    x_start : left  edge of the OPTION columns (A column, after the number column)
    x_end   : right edge of the last option column
    y_start : top   of the first question row
    y_end   : bottom of the last question row

    How to calibrate:
        Run `python main.py --image sheet.jpg --debug` to see the warped
        sheet.  Measure pixel coordinates of the bubble area, divide by
        image width/height, and update x_start / x_end / y_start / y_end.
    """
    q_start: int
    q_end:   int
    x_start: float
    x_end:   float
    y_start: float
    y_end:   float

    @property
    def num_questions(self) -> int:
        return self.q_end - self.q_start + 1


# ---------------------------------------------------------------------------
# Built-in layout presets
# ---------------------------------------------------------------------------

def layout_reading() -> List[ColumnGroup]:
    """
    Reading sheet: questions 101-200, 4 options (A-D), two columns of 50.

    Left  column: q101-150   Right column: q151-200
    ┌──────────────────────────────────────────────┐
    │ [#][A][B][C][D]  (name/class)  [#][A][B][C][D] │
    │      …                               …        │
    └──────────────────────────────────────────────┘

    Tweak these values after inspecting --debug warped output.
    """
    return [
        ColumnGroup(q_start=101, q_end=150,
                    x_start=0.11, x_end=0.42,
                    y_start=0.01, y_end=0.99),
        ColumnGroup(q_start=151, q_end=200,
                    x_start=0.63, x_end=0.95,
                    y_start=0.01, y_end=0.99),
    ]


def layout_listening() -> List[ColumnGroup]:
    """
    Listening sheet: questions 1-100, 4 options (A-D), two columns of 50.
    """
    return [
        ColumnGroup(q_start=1,  q_end=50,
                    x_start=0.11, x_end=0.42,
                    y_start=0.01, y_end=0.99),
        ColumnGroup(q_start=51, q_end=100,
                    x_start=0.63, x_end=0.95,
                    y_start=0.01, y_end=0.99),
    ]


def layout_simple(n: int = 10, opts: int = 5) -> List[ColumnGroup]:
    """Single-column layout for a small exam (backward-compatible default)."""
    return [
        ColumnGroup(q_start=1, q_end=n,
                    x_start=0.15, x_end=0.85,
                    y_start=0.20, y_end=0.90),
    ]


# Preset registry — used by the CLI --layout flag
LAYOUTS: Dict[str, callable] = {
    "reading":   layout_reading,
    "listening": layout_listening,
    "simple":    layout_simple,
}

# ---------------------------------------------------------------------------
# Answer key helpers
# ---------------------------------------------------------------------------

# Placeholder — replace with the real gabarito before running
DEFAULT_ANSWER_KEY: Dict[int, str] = {}


# ---------------------------------------------------------------------------
# Main config dataclass
# ---------------------------------------------------------------------------

@dataclass
class Config:
    # ── Exam ──────────────────────────────────────────────────────────────
    num_options:   int  = 4                   # A B C D
    answer_key:    Dict[int, str] = field(default_factory=dict)
    column_groups: List[ColumnGroup] = field(
        default_factory=lambda: layout_reading()
    )

    # ── Derived ────────────────────────────────────────────────────────────
    @property
    def num_questions(self) -> int:
        return sum(cg.num_questions for cg in self.column_groups)

    @property
    def options(self) -> List[str]:
        return list("ABCDEFGHIJ")[: self.num_options]

    # ── Warp output ────────────────────────────────────────────────────────
    warp_width:  int = 900
    warp_height: int = 1200

    # ── Detection tuning ──────────────────────────────────────────────────
    # Minimum contour area to be considered the exam sheet
    min_sheet_area: int = 8_000

    # Fill ratio threshold — fraction of dark pixels required to count a
    # cell as "marked".  Lower values work better for pen marks (0.30-0.40).
    fill_threshold: float = 0.30

    # Minimum circularity for the contour-based bubble strategy
    # (not used for rectangular-cell sheets)
    min_circularity: float = 0.65

    # ── Camera ────────────────────────────────────────────────────────────
    camera_index: int = 0
