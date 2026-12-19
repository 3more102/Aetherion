"""Provenance, exact-dedup and split-isolation regression tests."""
import json
from pathlib import Path
import pytest
from aetherion.data import prepare


def make_dataset(path: Path, count: int = 12):
    items = []
    for i in range(count):
        items.append({"id": f"d{i}", "source": f"source{i}", "license": "CC0-1.0",
                      "authorized": True, "text": f"Original test document {i}.\r\nText"})
    items.append({"id": "duplicate", "source": "reprint", "license": "CC0-1.0",
                  "authorized": True, "text": items[0]["text"]})
    path.write_text("".join(json.dumps(x) + "\n" for x in items), encoding="utf-8")


def test_preparation_is_reproducible_and_no_group_leaks(tmp_path):
    path = tmp_path / "input.jsonl"
    make_dataset(path)
    a, b = tmp_path / "a", tmp_path / "b"
    m1, m2 = prepare([path], a), prepare([path], b)
    assert m1 == m2
    assert m1["exact_duplicates_removed"] == 1
    groups = []
    hashes = []
    for name in ("train", "validation", "test"):
        docs = [json.loads(line) for line in (a / f"{name}.jsonl").read_text().splitlines()]
        assert docs
        groups.append({d["group"] for d in docs})
        hashes.append({d["sha256"] for d in docs})
        assert "\r" not in (a / f"{name}.txt").read_text()
        assert (a / f"{name}.txt").read_bytes() == (b / f"{name}.txt").read_bytes()
    for i in range(3):
        for j in range(i + 1, 3):
            assert groups[i].isdisjoint(groups[j])
            assert hashes[i].isdisjoint(hashes[j])
    assert (a / "manifest.json").exists()
    with pytest.raises(FileExistsError):
        prepare([path], a)


def test_permission_and_source_group_requirements(tmp_path):
    path = tmp_path / "no-auth.jsonl"
    path.write_text(json.dumps({"id":"1","source":"x","license":"CC0","text":"hello"}), encoding="utf-8")
    with pytest.raises(ValueError, match="authorized=true"):
        prepare([path], tmp_path / "out")
    path = tmp_path / "too-few.jsonl"
    make_dataset(path, count=2)
    with pytest.raises(ValueError, match="three distinct"):
        prepare([path], tmp_path / "out2")


@pytest.mark.parametrize("command, escaped", [
    ("prepare_data.py", False),
    ("audit_corpus.py", True),
    ("screen_corpus.py", True),
])
def test_corpus_clis_preserve_unicode_line_separators(tmp_path, command, escaped):
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    path = tmp_path / "input.jsonl"
    output = tmp_path / "prepared"
    # These are valid unescaped JSON string characters, not JSONL delimiters.
    texts = [f"فقرة {i}\u2028السطر\u2029الفقرة\u0085النهاية" for i in range(3)]
    rows = [json.dumps({"id": str(i), "source": f"source{i}", "license": "CC0-1.0",
                        "authorized": True, "text": text}, ensure_ascii=escaped)
            for i, text in enumerate(texts)]
    # Exercise both CRLF separators and an unterminated final record.
    path.write_bytes("\r\n".join(rows).encode("utf-8"))

    def run(script, *args):
        return subprocess.run([sys.executable, str(root / script), *map(str, args)],
                              cwd=root, capture_output=True, text=True, encoding="utf-8")

    prepared = run("prepare_data.py", path, "--output-dir", output)
    assert prepared.returncode == 0, prepared.stderr
    expected = []
    for split in ("train", "validation", "test"):
        payload = (output / f"{split}.jsonl").read_bytes().decode("utf-8")
        rows = [json.loads(line) for line in payload.split("\n") if line]
        assert len(rows) == 1
        expected.append(rows[0]["text"])
        assert (output / f"{split}.txt").read_bytes() == (rows[0]["text"] + "\n").encode()
    assert sorted(expected) == sorted(texts)
    if command != "prepare_data.py":
        result = run(command, output, "--allow-license", "CC0-1.0")
        assert result.returncode == 0, result.stderr
        report = json.loads(result.stdout)
        if command == "audit_corpus.py":
            assert {k: v["documents"] for k, v in report["splits"].items()} == dict.fromkeys(
                ("train", "validation", "test"), 1)
        else:
            assert report["split_document_counts"] == dict.fromkeys(("train", "validation", "test"), 1)
            assert report["requires_manual_review"] is False
