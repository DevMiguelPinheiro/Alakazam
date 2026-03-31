"""
Luxray Vision — OMR Reader  (rectangular-cell edition)

This module handles answer sheets where students mark one of four
rectangular cells (A / B / C / D) per question by filling or crossing
the box with a pen or pencil.

Layout example (two-column, 50 questions each):
    ┌───┬───┬───┬───┬───┐  ┌───┬───┬───┬───┬───┐
    │101│ A │ B │ C │ D │  │151│ A │ B │ C │ D │
    ├───┼───┼───┼───┼───┤  ├───┼───┼───┼───┼───┤
    │102│ A │ B │ C │ D │  │152│ A │ B │ C │ D │
    │ … │ … │ … │ … │ … │  │ … │ … │ … │ … │ … │
    └───┴───┴───┴───┴───┘  └───┴───┴───┴───┴───┘

Detection strategy (grid-based):
    For each ColumnGroup defined in the Config:
    1. Crop the bubble region (x_start…x_end × y_start…y_end of warped sheet)
    2. Divide into (num_questions × num_options) equal cells
    3. For each question row, compute the fill ratio of every option cell
    4. The cell with the highest ratio that exceeds fill_threshold = marked answer
    5. If no cell exceeds the threshold → question is blank

    The fill ratio is the fraction of dark pixels (255 in THRESH_BINARY_INV
    binary image) inside the cell, with a small inset margin to ignore the
    printed grid borders.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import Config, ColumnGroup

# Type aliases
BubbleKey  = Tuple[int, int]   # (q_num, opt_idx)  — q_num is 1-based
BubbleInfo = Dict              # {rect, fill_ratio, filled}
BubbleMap  = Dict[BubbleKey, BubbleInfo]
Answers    = Dict[int, Optional[str]]


class OMRReader:
    def __init__(self, config: Config) -> None:
        self.cfg = config

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def read_answers(
        self,
        binary:      np.ndarray,
        color_sheet: np.ndarray,   # kept for API compatibility / future use
    ) -> Tuple[Answers, BubbleMap]:
        """
        Read marked answers from the preprocessed binary image.

        Parameters
        ----------
        binary       : THRESH_BINARY_INV image — dark pixels = background,
                       white pixels = marks / printed ink
        color_sheet  : BGR warped sheet (same size as binary)

        Returns
        -------
        answers    : {q_num: letter | None}   (1-based question numbers)
        bubble_map : {(q_num, opt_idx): BubbleInfo}  for visualisation
        """
        answers:    Answers   = {}
        bubble_map: BubbleMap = {}

        for cg in self.cfg.column_groups:
            a, bm = self._read_column_group(binary, cg)
            answers.update(a)
            bubble_map.update(bm)

        return answers, bubble_map

    # ------------------------------------------------------------------
    # Per-column-group logic
    # ------------------------------------------------------------------

    def _read_column_group(
        self,
        binary: np.ndarray,
        cg:     ColumnGroup,
    ) -> Tuple[Answers, BubbleMap]:
        """Grid-based reading for one ColumnGroup."""
        h, w = binary.shape[:2]

        # Absolute pixel boundaries of this column group's bubble region
        x0 = int(cg.x_start * w)
        x1 = int(cg.x_end   * w)
        y0 = int(cg.y_start * h)
        y1 = int(cg.y_end   * h)

        n_q    = cg.num_questions
        n_opt  = self.cfg.num_options

        cell_w = (x1 - x0) / n_opt
        cell_h = (y1 - y0) / n_q

        answers:    Answers   = {}
        bubble_map: BubbleMap = {}

        for q_offset in range(n_q):
            q_num = cg.q_start + q_offset
            fills: List[float] = []

            for opt_idx in range(n_opt):
                # Outer cell pixel boundaries
                cx0 = int(x0 + opt_idx * cell_w)
                cy0 = int(y0 + q_offset * cell_h)
                cx1 = int(cx0 + cell_w)
                cy1 = int(cy0 + cell_h)

                # Inner margin: 12% on each side to exclude printed grid lines
                # and the letter printed in the cell
                mx = max(2, int(cell_w * 0.12))
                my = max(2, int(cell_h * 0.12))

                cell = binary[cy0 + my : cy1 - my, cx0 + mx : cx1 - mx]

                if cell.size == 0:
                    fills.append(0.0)
                    bubble_map[(q_num, opt_idx)] = {
                        "rect":       (cx0, cy0, int(cell_w), int(cell_h)),
                        "fill_ratio": 0.0,
                        "filled":     False,
                    }
                    continue

                fill = float(cv2.countNonZero(cell)) / float(cell.size)
                fills.append(fill)
                bubble_map[(q_num, opt_idx)] = {
                    "rect":       (cx0, cy0, int(cell_w), int(cell_h)),
                    "fill_ratio": fill,
                    "filled":     False,
                }

            # Determine the marked option for this question
            best_fill = max(fills) if fills else 0.0
            if best_fill >= self.cfg.fill_threshold:
                best_idx = fills.index(best_fill)
                answers[q_num] = self.cfg.options[best_idx]
                bubble_map[(q_num, best_idx)]["filled"] = True
            else:
                answers[q_num] = None   # blank / unanswered

        return answers, bubble_map

    # ------------------------------------------------------------------
    # Debug helper
    # ------------------------------------------------------------------

    def draw_grid_overlay(
        self,
        color_sheet: np.ndarray,
    ) -> np.ndarray:
        """
        Draw the configured grid lines on top of the warped colour sheet.
        Useful in --debug mode to verify the grid is aligned before grading.
        """
        out = color_sheet.copy()
        h, w = out.shape[:2]

        for cg in self.cfg.column_groups:
            x0 = int(cg.x_start * w)
            x1 = int(cg.x_end   * w)
            y0 = int(cg.y_start * h)
            y1 = int(cg.y_end   * h)

            n_q   = cg.num_questions
            n_opt = self.cfg.num_options
            cell_w = (x1 - x0) / n_opt
            cell_h = (y1 - y0) / n_q

            # Horizontal lines (question rows)
            for q in range(n_q + 1):
                y = int(y0 + q * cell_h)
                cv2.line(out, (x0, y), (x1, y), (0, 255, 255), 1)

            # Vertical lines (option columns)
            for o in range(n_opt + 1):
                x = int(x0 + o * cell_w)
                cv2.line(out, (x, y0), (x, y1), (0, 255, 255), 1)

            # Label first and last question
            cv2.putText(out, f"Q{cg.q_start}", (x0, y0 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            cv2.putText(out, f"Q{cg.q_end}",   (x0, y1 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        return out
