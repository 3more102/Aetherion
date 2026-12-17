"""Numeric task grader regression tests."""
import importlib.util
from pathlib import Path
import unittest

# Import the offline scorer without initializing the package's PyTorch stack.
path = Path(__file__).resolve().parents[1] / "aetherion" / "task_eval.py"
spec = importlib.util.spec_from_file_location("aetherion_task_eval", path)
grader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grader)


class NumericTaskGraderTests(unittest.TestCase):
    def test_equivalent_fraction_spellings(self):
        cases = [("1.5/3", "0.5"), ("+.5/-2", "-0.25"), ("1/+2", "1/2"),
                 ("-1/-2", "0.5"), ("4./2", "2")]
        for prediction, expected in cases:
            with self.subTest(prediction=prediction):
                task = {"kind": "numeric", "answer": expected}
                self.assertEqual(grader.score(task, prediction), {"correct": True})

    def test_fraction_reference_used_by_aggregate(self):
        tasks = [{"id": "ratio", "kind": "numeric", "answer": "2.5/+5"},
                 {"id": "control", "kind": "numeric", "answer": "-0.25"}]
        summary = grader.summarize(tasks, {"ratio": "1/2", "control": "0.25"})
        self.assertEqual(summary["by_kind"]["numeric"],
                         {"count": 2, "correct": 1, "correct_rate": 0.5})
        self.assertEqual([row["correct"] for row in summary["details"]], [True, False])

    def test_invalid_fraction_stays_incorrect(self):
        task = {"kind": "numeric", "answer": "0.5"}
        for prediction in ("1.5/0", "1/-0", "1/2/3", "1 /2", "1/2.0",
                           "1e0/2", "1/2 extra", "1" * 129):
            with self.subTest(prediction=prediction):
                self.assertEqual(grader.score(task, prediction), {"correct": False})

    def test_existing_integer_decimal_and_unsigned_fraction(self):
        for expected, prediction in [("0.5", " 1/2 "), ("4", "4.0"), ("3/4", "0.75")]:
            with self.subTest(prediction=prediction):
                task = {"kind": "numeric", "answer": expected}
                self.assertEqual(grader.score(task, prediction), {"correct": True})


if __name__ == "__main__":
    unittest.main()
