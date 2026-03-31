"""
Luxray Vision — Exam Grader
Compares the detected student answers against the answer key and
computes the final grade.
"""

from typing import Dict, Optional

from .config import Config


class ExamGrader:
    def __init__(self, config: Config) -> None:
        self.cfg = config

    def grade(self, answers: Dict[int, Optional[str]]) -> dict:
        """
        Compare *answers* against the configured answer key.

        Parameters
        ----------
        answers : {q_num: letter | None}
            Detected student answers from OMRReader.read_answers().
            q_num is 1-based; None means the question was left blank.

        Returns
        -------
        results : dict with keys:
            answers    – the student's detected answers
            answer_key – the correct answers from config
            correct    – count of correct answers
            wrong      – count of wrong answers (answered but wrong)
            blank      – count of unanswered questions
            total      – total number of questions
            score      – percentage (correct / total * 100)
            details    – per-question breakdown dict
        """
        key     = self.cfg.answer_key
        correct = 0
        wrong   = 0
        blank   = 0
        details: dict = {}

        # Derive the canonical question list from the column groups so the
        # grader works regardless of whether questions start at 1 or 101.
        all_q_nums = []
        for cg in self.cfg.column_groups:
            all_q_nums.extend(range(cg.q_start, cg.q_end + 1))

        total = len(all_q_nums)

        for q_num in all_q_nums:
            student_ans = answers.get(q_num)          # letter or None
            correct_ans = key.get(q_num)              # letter or None (undef)

            if student_ans is None:
                status = "blank"
                blank += 1
            elif student_ans == correct_ans:
                status = "correct"
                correct += 1
            else:
                status = "wrong"
                wrong += 1

            details[q_num] = {
                "student":     student_ans,
                "correct_ans": correct_ans,
                "status":      status,
            }

        score = (correct / total * 100.0) if total > 0 else 0.0

        return {
            "answers":    answers,
            "answer_key": key,
            "correct":    correct,
            "wrong":      wrong,
            "blank":      blank,
            "total":      total,
            "score":      round(score, 2),
            "details":    details,
        }
