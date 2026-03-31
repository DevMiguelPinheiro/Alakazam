"""
Luxray Vision — Result Display

Renders grading results as:
  1. A visual overlay on the warped sheet (colour-coded rectangles)
  2. A summary panel appended below the sheet
  3. A formatted table printed to the terminal

Colour convention (BGR):
  GREEN  — correct answer (cell the student marked)
  RED    — wrong answer   (cell the student marked)
  YELLOW — blank question (no cell was sufficiently filled)
  CYAN   — grid alignment overlay (debug mode)
"""

import cv2
import numpy as np
from typing import Optional

from .config import Config
from .omr_reader import BubbleMap, Answers

# BGR palette
GREEN  = (0,   210,   0)
RED    = (0,   0,   220)
YELLOW = (0,   200, 255)
WHITE  = (255, 255, 255)
DARK   = (28,  28,   28)
GRAY   = (160, 160, 160)


class ResultDisplay:
    def __init__(self, config: Config) -> None:
        self.cfg = config

    # ------------------------------------------------------------------
    # Visual rendering — warped sheet with colour overlay
    # ------------------------------------------------------------------

    def render_results(
        self,
        sheet:      np.ndarray,
        results:    dict,
        bubble_map: BubbleMap,
    ) -> np.ndarray:
        """
        Draw a coloured rectangle on every marked cell and append a
        summary panel at the bottom.

        Green  = student's answer is correct
        Red    = student's answer is wrong
        Yellow = question was left blank (no cell filled enough)
        """
        canvas  = sheet.copy()
        details = results.get("details", {})

        # ── Draw rectangles on marked cells ───────────────────────────
        for (q_num, opt_idx), info in bubble_map.items():
            if not info.get("filled", False):
                continue

            detail = details.get(q_num, {})
            status = detail.get("status", "blank")
            colour = GREEN if status == "correct" else RED

            x, y, bw, bh = info["rect"]
            # Thick outline on the marked cell
            cv2.rectangle(canvas, (x, y), (x + bw, y + bh), colour, 3)

            # Small label above the cell
            letter = self.cfg.options[opt_idx]
            symbol = "OK" if status == "correct" else "X"
            cv2.putText(
                canvas, f"{letter}{symbol}",
                (x + 2, max(y - 2, 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, colour, 1, cv2.LINE_AA,
            )

        # ── Mark blank questions with a thin yellow border ─────────────
        for q_num, detail in details.items():
            if detail.get("status") != "blank":
                continue
            # Highlight all cells in this row faintly
            for opt_idx in range(self.cfg.num_options):
                info = bubble_map.get((q_num, opt_idx))
                if info is None:
                    continue
                x, y, bw, bh = info["rect"]
                cv2.rectangle(canvas, (x, y), (x + bw, y + bh), YELLOW, 1)

        # ── Append summary panel ───────────────────────────────────────
        summary = self._build_summary_panel(canvas.shape[1], results)
        return np.vstack([canvas, summary])

    def _build_summary_panel(self, width: int, results: dict) -> np.ndarray:
        h     = 120
        panel = np.full((h, width, 3), DARK, dtype=np.uint8)

        score   = results.get("score",   0)
        correct = results.get("correct", 0)
        wrong   = results.get("wrong",   0)
        blank   = results.get("blank",   0)
        total   = results.get("total",   0)

        score_col = GREEN if score >= 60 else RED

        # Score (large)
        cv2.putText(panel, f"Score: {score:.1f}%",
                    (14, 40), cv2.FONT_HERSHEY_DUPLEX, 1.1,
                    score_col, 2, cv2.LINE_AA)

        # Breakdown
        cv2.putText(panel,
                    f"Correct: {correct}   Wrong: {wrong}   "
                    f"Blank: {blank}   Total: {total}",
                    (14, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    WHITE, 1, cv2.LINE_AA)

        # Progress bar
        bx, by, bw, bh = 14, 86, width - 28, 18
        cv2.rectangle(panel, (bx, by), (bx + bw, by + bh), (70, 70, 70), -1)
        if total > 0:
            filled_w = int(bw * correct / total)
            cv2.rectangle(panel, (bx, by), (bx + filled_w, by + bh), GREEN, -1)
        cv2.rectangle(panel, (bx, by), (bx + bw, by + bh), GRAY, 1)

        return panel

    # ------------------------------------------------------------------
    # Live preview overlay
    # ------------------------------------------------------------------

    @staticmethod
    def overlay_detection_status(
        frame:   np.ndarray,
        corners: Optional[np.ndarray],
    ) -> np.ndarray:
        out = frame.copy()
        h   = out.shape[0]

        if corners is not None:
            cv2.drawContours(out, [corners], -1, GREEN, 3)
            msg, col = "Folha detectada  |  SPACE = corrigir", GREEN
        else:
            msg, col = "Aponte a camera para a folha de respostas...", RED

        cv2.putText(out, msg,  (12, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
        cv2.putText(out, "SPACE=corrigir   S=salvar   R=limpar   Q=sair",
                    (12, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
        return out

    # ------------------------------------------------------------------
    # Terminal report
    # ------------------------------------------------------------------

    def print_results(self, results: dict) -> None:
        details = results["details"]
        sep     = "─" * 52

        print(f"\n{'LUXRAY VISION — GRADE REPORT':^52}")
        print(sep)
        print(f"  {'Q':<6} {'Student':^8} {'Key':^6} {'Status':<10}")
        print(sep)

        for q_num in sorted(details.keys()):
            d          = details[q_num]
            student    = d["student"]    or "—"
            correct_a  = d["correct_ans"] or "?"
            status     = d["status"].upper()
            icon       = "+" if status == "CORRECT" else ("-" if status == "WRONG" else " ")
            print(f"  {q_num:<6} {student:^8} {correct_a:^6} {icon} {status}")

        print(sep)
        print(f"  Score   : {results['score']:.1f}%")
        print(f"  Correct : {results['correct']} / {results['total']}")
        print(f"  Wrong   : {results['wrong']}")
        print(f"  Blank   : {results['blank']}")
        print(sep + "\n")
