"""Quick smoke tests — no OpenCV windows opened."""
import json
import os

import cv2
import numpy as np

from src.config import Config, ColumnGroup, layout_reading, layout_listening
from src.utils import order_points, save_results
from src.preprocessor import ImagePreprocessor
from src.grader import ExamGrader
from src.omr_reader import OMRReader


# ---------------------------------------------------------------------------

def test_grader():
    cfg = Config(
        num_options=4,
        answer_key={101: "A", 102: "B", 103: "C", 104: "D"},
        column_groups=[ColumnGroup(q_start=101, q_end=104,
                                   x_start=0.0, x_end=1.0,
                                   y_start=0.0, y_end=1.0)],
    )
    g = ExamGrader(cfg)
    r = g.grade({101: "A", 102: "B", 103: "X", 104: None})
    assert r["correct"] == 2, r
    assert r["wrong"]   == 1, r
    assert r["blank"]   == 1, r
    assert r["score"]   == 50.0, r
    print("PASS  grader")


def test_order_points():
    pts  = np.array([[100, 0], [0, 100], [0, 0], [100, 100]], dtype="float32")
    rect = order_points(pts)
    assert list(rect[0]) == [0.0, 0.0]
    assert list(rect[2]) == [100.0, 100.0]
    print("PASS  order_points")


def test_preprocessor():
    img    = np.full((300, 400, 3), 230, dtype="uint8")
    binary = ImagePreprocessor().process(img)
    assert binary.shape == (300, 400)
    assert binary.dtype  == np.uint8
    print("PASS  preprocessor")


def test_save_json():
    cfg = Config(num_options=4,
                 answer_key={1: "A", 2: "B"},
                 column_groups=[ColumnGroup(1, 2, 0, 1, 0, 1)])
    r   = ExamGrader(cfg).grade({1: "A", 2: "C"})
    path = "data/results/_tmp.json"
    save_results(r, path)
    with open(path) as f:
        loaded = json.load(f)
    assert loaded["score"] == r["score"]
    os.remove(path)
    print("PASS  save JSON")


def test_save_csv():
    cfg = Config(num_options=4,
                 answer_key={1: "A", 2: "B"},
                 column_groups=[ColumnGroup(1, 2, 0, 1, 0, 1)])
    r   = ExamGrader(cfg).grade({1: "A", 2: "C"})
    path = "data/results/_tmp.csv"
    save_results(r, path)
    assert os.path.exists(path)
    os.remove(path)
    print("PASS  save CSV")


def test_omr_two_column():
    """
    Synthetic two-column layout test.
    Left  column: Q101-104 (4 questions, 4 options A-D)
    Right column: Q105-108

    We fill each correct option column with white pixels and verify the
    OMR reader detects them.
    """
    H, W = 400, 800

    # Define two symmetric column groups
    left  = ColumnGroup(q_start=101, q_end=104, x_start=0.0,  x_end=0.45,
                        y_start=0.0, y_end=1.0)
    right = ColumnGroup(q_start=105, q_end=108, x_start=0.55, x_end=1.00,
                        y_start=0.0, y_end=1.0)

    cfg = Config(
        num_options=4,
        answer_key={},
        column_groups=[left, right],
        fill_threshold=0.30,
    )
    omr = OMRReader(cfg)

    # Build a blank binary image
    binary = np.zeros((H, W), dtype=np.uint8)

    # Fill the correct cells for both column groups
    # Q101→A(col0), Q102→B(col1), Q103→C(col2), Q104→D(col3)
    # Q105→D(col3), Q106→C(col2), Q107→B(col1), Q108→A(col0)
    expected = {101: "A", 102: "B", 103: "C", 104: "D",
                105: "D", 106: "C", 107: "B", 108: "A"}

    for cg in [left, right]:
        x0 = int(cg.x_start * W)
        x1 = int(cg.x_end   * W)
        y0 = int(cg.y_start * H)
        y1 = int(cg.y_end   * H)
        cell_w = (x1 - x0) / cfg.num_options
        cell_h = (y1 - y0) / cg.num_questions

        for q_off in range(cg.num_questions):
            q_num   = cg.q_start + q_off
            opt_idx = cfg.options.index(expected[q_num])

            cx0 = int(x0 + opt_idx * cell_w)
            cy0 = int(y0 + q_off   * cell_h)
            cx1 = int(cx0 + cell_w)
            cy1 = int(cy0 + cell_h)
            cv2.rectangle(binary, (cx0, cy0), (cx1, cy1), 255, -1)

    answers, bubble_map = omr.read_answers(
        binary, np.zeros((H, W, 3), dtype=np.uint8)
    )

    for q_num, letter in expected.items():
        assert answers.get(q_num) == letter, \
            f"Q{q_num}: expected {letter}, got {answers.get(q_num)}"

    print("PASS  omr two-column layout")


def test_layout_presets():
    r = layout_reading()
    assert len(r) == 2
    assert r[0].q_start == 101 and r[0].q_end == 150
    assert r[1].q_start == 151 and r[1].q_end == 200

    li = layout_listening()
    assert li[0].q_start == 1  and li[0].q_end == 50
    assert li[1].q_start == 51 and li[1].q_end == 100
    print("PASS  layout presets")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_grader()
    test_order_points()
    test_preprocessor()
    test_save_json()
    test_save_csv()
    test_omr_two_column()
    test_layout_presets()
    print("\nAll smoke tests passed.")
