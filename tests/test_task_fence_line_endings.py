"""Regression coverage for LF and CRLF in offline Python scoring."""
import json
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("reference_eol, prediction_eol", [
    ("\n", "\n"),
    ("\n", "\r\n"),
    ("\r\n", "\n"),
    ("\r\n", "\r\n"),
])
def test_cli_python_fence_line_endings(tmp_path, reference_eol, prediction_eol):
    root = Path(__file__).resolve().parents[1]
    tasks = tmp_path / "tasks.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    code = ["```python", "def square(x):", "    return x*x", "```"]
    cases = (
        ("equal", prediction_eol.join(code), True, True),
        ("different", prediction_eol.join(code).replace("x*x", "x+x"), True, False),
        ("not-one-fence", prediction_eol.join(code) + prediction_eol + "extra", False, False),
    )
    tasks.write_text("".join(json.dumps({
        "id": key, "kind": "python", "prompt": "Implement square.",
        "answer": reference_eol.join(code),
    }) + "\n" for key, _, _, _ in cases), encoding="utf-8")
    predictions.write_text("".join(json.dumps({
        "id": key, "prediction": prediction,
    }) + "\n" for key, prediction, _, _ in cases), encoding="utf-8")

    proc = subprocess.run([sys.executable, str(root / "evaluate_tasks.py"),
                           "--tasks", str(tasks), "--predictions", str(predictions)],
                          capture_output=True, text=True, cwd=root)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["mode"] == "offline"
    assert report["details"] == [
        {"id": key, "kind": "python", "valid_syntax": valid, "ast_exact": match}
        for key, _, valid, match in cases
    ]
    assert report["by_kind"]["python"]["ast_exact_rate"] == pytest.approx(1 / 3)
    assert report["by_kind"]["python"]["valid_syntax_rate"] == pytest.approx(2 / 3)
