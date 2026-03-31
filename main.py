"""
Luxray Vision — Entry Point
Automatic grader for rectangular-cell answer sheets (A/B/C/D).

Usage examples
--------------
# Webcam, Reading sheet (default):
    python main.py

# Image file:
    python main.py --image sheet.jpg

# Listening sheet (questions 1-100):
    python main.py --image listening.jpg --layout listening

# Save results:
    python main.py --image sheet.jpg --save data/results/student.json
    python main.py --image sheet.jpg --save data/results/student.csv

# Show intermediate debug windows (grid alignment check):
    python main.py --image sheet.jpg --debug

Keyboard shortcuts (webcam mode)
---------------------------------
  SPACE   capture current frame and grade
  S       save last result  (uses --save path, or data/results/result.json)
  R       reset / clear result overlay
  Q / ESC quit
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

from src.config import Config, LAYOUTS, layout_reading
from src.capture import CameraCapture
from src.sheet_detector import SheetDetector
from src.preprocessor import ImagePreprocessor
from src.omr_reader import OMRReader
from src.grader import ExamGrader
from src.display import ResultDisplay
from src.utils import save_results


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def process_image(image, config: Config, debug: bool = False):
    """
    Run the full grading pipeline on one BGR image.

    Returns (results, bubble_map, warped_sheet) on success,
    or       (None,    None,       None)         on failure.
    """
    detector    = SheetDetector(config)
    preprocessor = ImagePreprocessor()
    omr         = OMRReader(config)
    grader      = ExamGrader(config)

    # 1 ── Detect sheet and apply perspective correction
    sheet, corners = detector.detect(image)
    if sheet is None:
        print("  [pipeline] Sheet not detected.  "
              "Ensure the whole sheet is visible and well-lit.")
        return None, None, None

    # 2 ── Preprocess for OMR
    binary = preprocessor.process(sheet)

    if debug:
        grid_vis = omr.draw_grid_overlay(sheet)
        cv2.imshow("Debug — Warped sheet + grid", grid_vis)
        cv2.imshow("Debug — Binary",              binary)
        cv2.waitKey(1)

    # 3 ── Read marked cells
    answers, bubble_map = omr.read_answers(binary, sheet)
    if not answers:
        print("  [pipeline] Could not read any answers.  "
              "Adjust grid coordinates in src/config.py → ColumnGroup.")
        return None, None, None

    # 4 ── Grade
    results = grader.grade(answers)
    return results, bubble_map, sheet


# ---------------------------------------------------------------------------
# Webcam mode
# ---------------------------------------------------------------------------

def run_webcam(args, config: Config) -> None:
    display = ResultDisplay(config)

    print("\n" + "=" * 54)
    print("  LUXRAY VISION — Answer Sheet Grader")
    print("=" * 54)
    print("  SPACE   → capture & grade")
    print("  S       → save last result")
    print("  R       → clear result overlay")
    print("  Q / ESC → quit")
    print("=" * 54 + "\n")

    try:
        cam = CameraCapture(args.camera)
    except RuntimeError as e:
        print(f"Camera error: {e}")
        sys.exit(1)

    last_results   = None
    result_overlay = None
    save_path      = args.save or "data/results/result.json"
    detector       = SheetDetector(config)

    with cam:
        while True:
            frame = cam.read_frame()
            if frame is None:
                continue

            # Live outline preview
            _, corners = detector.detect(frame)
            preview    = display.overlay_detection_status(frame, corners)

            cv2.imshow("Luxray Vision", preview)
            if result_overlay is not None:
                cv2.imshow("Grading Results", result_overlay)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):            # Quit
                break
            elif key == ord(" "):                # Capture & grade
                print("Capturing frame…")
                results, bubble_map, sheet = process_image(
                    frame, config, debug=args.debug
                )
                if results is not None:
                    last_results   = results
                    result_overlay = display.render_results(sheet, results, bubble_map)
                    display.print_results(results)
                else:
                    print("  Try again — make sure the sheet fills the frame.")
            elif key == ord("s"):                # Save
                if last_results:
                    save_results(last_results, save_path)
                    print(f"  Saved → {save_path}")
                else:
                    print("  Nothing to save yet.")
            elif key == ord("r"):                # Reset
                result_overlay = None
                last_results   = None
                cv2.destroyWindow("Grading Results")

    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Image-file mode
# ---------------------------------------------------------------------------

def run_image(args, config: Config) -> None:
    image = cv2.imread(args.image)
    if image is None:
        print(f"Error: cannot load '{args.image}'")
        sys.exit(1)

    print(f"\nProcessing: {args.image}")
    display = ResultDisplay(config)

    results, bubble_map, sheet = process_image(image, config, debug=args.debug)
    if results is None:
        print("\nGrading failed.  Tips:")
        print("  • Run with --debug to see the warped sheet and grid overlay")
        print("  • Adjust ColumnGroup x_start/x_end/y_start/y_end in src/config.py")
        print("  • Lower fill_threshold in Config if marks are not being detected")
        sys.exit(1)

    display.print_results(results)
    overlay = display.render_results(sheet, results, bubble_map)

    cv2.imshow("Luxray Vision — Input",   image)
    cv2.imshow("Luxray Vision — Results", overlay)

    if args.save:
        save_results(results, args.save)
        print(f"Saved → {args.save}")

    print("Press any key to close…")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

GABARITO_PATH = Path("data/gabarito.json")


def load_gabarito(path: Path) -> dict:
    """
    Load the answer key from a JSON file.

    Expected format: {"1": "A", "2": "C", ...}
    Keys are converted to int. Null values are ignored (question not in key).
    """
    if not path.exists():
        print(f"  [gabarito] Arquivo nao encontrado: {path}")
        print("  Rode sem gabarito ou crie data/gabarito.json.")
        return {}

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    key = {}
    for k, v in raw.items():
        if k.startswith("_"):          # skip comment fields
            continue
        if v is None:                  # unanswered question in template
            continue
        v = str(v).strip().upper()
        if v in ("A", "B", "C", "D"):
            key[int(k)] = v
        else:
            print(f"  [gabarito] Valor invalido na questao {k}: '{v}' — ignorado.")

    if key:
        print(f"  [gabarito] {len(key)} questoes carregadas de {path}")
    else:
        print(f"  [gabarito] Nenhuma resposta encontrada em {path}.")
        print("  Preencha o arquivo com A, B, C ou D para cada questao.")

    return key


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Luxray Vision — Correcao Automatica de Provas",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--image",    type=str, default=None,
                   help="Caminho para imagem (sem este argumento usa webcam).")
    p.add_argument("--camera",   type=int, default=0,
                   help="Indice da webcam (padrao 0).")
    p.add_argument("--layout",   type=str, default="reading",
                   choices=list(LAYOUTS.keys()),
                   help="Layout da folha: reading | listening | simple\n"
                        "  reading   — Q101-200, duas colunas (padrao)\n"
                        "  listening — Q1-100,   duas colunas\n"
                        "  simple    — Q1-10,    uma coluna")
    p.add_argument("--gabarito", type=str, default=str(GABARITO_PATH),
                   help=f"Caminho do gabarito JSON (padrao: {GABARITO_PATH}).")
    p.add_argument("--save",     type=str, default=None,
                   help="Salvar resultado em .json ou .csv.")
    p.add_argument("--debug",    action="store_true",
                   help="Mostrar janelas intermediarias de debug.")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    layout_fn  = LAYOUTS[args.layout]
    answer_key = load_gabarito(Path(args.gabarito))
    return Config(
        num_options=4,
        answer_key=answer_key,
        column_groups=layout_fn(),
    )


# ---------------------------------------------------------------------------

def main() -> None:
    args   = parse_args()
    config = build_config(args)

    if args.image:
        run_image(args, config)
    else:
        run_webcam(args, config)


if __name__ == "__main__":
    main()
