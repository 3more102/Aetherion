"""Offline scoring must not silently choose a duplicate field in a record."""
import json
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("duplicate", [None, "answer", "prediction", "id"])
def test_offline_jsonl_fields_are_unambiguous(tmp_path, duplicate):
    root = Path(__file__).resolve().parents[1]
    tasks = tmp_path / "tasks.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    task = '{"id":"one","kind":"exact","prompt":"Say yes","answer":"yes"}'
    prediction = '{"id":"one","prediction":"yes"}'
    if duplicate == "answer":
        task = task.replace('"answer":"yes"', '"answer":"no","answer":"yes"')
    if duplicate == "prediction":
        prediction = prediction.replace('"prediction":"yes"', '"prediction":"no","prediction":"yes"')
    if duplicate == "id":
        prediction = prediction.replace('"id":"one"', '"id":"other","id":"one"')
    tasks.write_text("\n" + task + "\n", encoding="utf-8")
    predictions.write_text("\n" + prediction + "\n", encoding="utf-8")

    result = subprocess.run([sys.executable, str(root / "evaluate_tasks.py"), "--tasks",
                             str(tasks), "--predictions", str(predictions)],
                            capture_output=True, text=True, cwd=root)
    if duplicate is None:
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout)["by_kind"]["exact"]["correct_rate"] == 1
    else:
        file = tasks if duplicate == "answer" else predictions
        assert result.returncode == 2, result.stdout
        assert result.stdout == ""
        assert f"{file}:2: Duplicate JSON field: {duplicate}" in result.stderr
        assert "Traceback" not in result.stderr
