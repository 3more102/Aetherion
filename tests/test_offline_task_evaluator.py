"""Run the offline scorer with all third-party site-packages disabled."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class OfflineTaskEvaluatorTests(unittest.TestCase):
    def test_standard_library_cli_preserves_report_results_and_provenance(self):
        task_path = ROOT / "data/eval_smoke_tasks.jsonl"
        task_bytes = task_path.read_bytes()
        tasks = [json.loads(line) for line in task_bytes.splitlines()]
        predictions = [
            {"id": task["id"], "prediction": task["answer"]} for task in tasks
        ]
        # Equivalent decimal form and a structurally equivalent Python answer.
        predictions[1]["prediction"] = "0.625"
        predictions[3]["prediction"] = "def square(x): return x * x"
        pred_bytes = b"".join(
            (json.dumps(pred) + "\n").encode("utf-8") for pred in predictions
        )

        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "predictions.jsonl"
            path.write_bytes(pred_bytes)
            result = subprocess.run(
                [sys.executable, "-BS", "evaluate_tasks.py", "--tasks", str(task_path),
                 "--predictions", str(path)],
                cwd=ROOT, check=False, capture_output=True, text=True,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["mode"], "offline")
        self.assertEqual(report["tasks_sha256"], hashlib.sha256(task_bytes).hexdigest())
        self.assertEqual(report["predictions_sha256"], hashlib.sha256(pred_bytes).hexdigest())
        self.assertEqual(report["by_kind"]["numeric"]["correct_rate"], 1.0)
        self.assertEqual(report["by_kind"]["exact"]["correct_rate"], 1.0)
        self.assertEqual(report["by_kind"]["python"]["ast_exact_rate"], 1.0)
        self.assertEqual(len(report["details"]), len(tasks))

    def test_public_model_names_remain_discoverable_but_lazy(self):
        result = subprocess.run(
            [sys.executable, "-BS", "-c",
             "import sys, aetherion; "
             "assert {'Aetherion', 'ModelConfig'} <= set(dir(aetherion)); "
             "assert 'aetherion.model' not in sys.modules; "
             "assert 'torch' not in sys.modules; "
             "assert not hasattr(aetherion, 'not_a_public_name'); "
             "assert 'aetherion.model' not in sys.modules"],
            cwd=ROOT, check=False, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_root_model_exports_are_resolved_and_cached_on_first_access(self):
        result = subprocess.run(
            [sys.executable, "-BS", "-c",
             "import sys, types, aetherion; "
             "model = types.ModuleType('aetherion.model'); "
             "model.Aetherion = type('Aetherion', (), {}); "
             "model.ModelConfig = type('ModelConfig', (), {}); "
             "sys.modules[model.__name__] = model; "
             "from aetherion import Aetherion, ModelConfig; "
             "assert Aetherion is model.Aetherion and ModelConfig is model.ModelConfig; "
             "assert vars(aetherion)['Aetherion'] is Aetherion; "
             "assert vars(aetherion)['ModelConfig'] is ModelConfig"],
            cwd=ROOT, check=False, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
