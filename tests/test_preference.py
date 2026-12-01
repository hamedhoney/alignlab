import json
from pathlib import Path

import pytest

from alignlab.evaluation.preference import analyze, load_results, paired_bootstrap, wilson_interval

ROOT = Path(__file__).resolve().parents[1]
RESULT = next((ROOT / "results/three-way").glob("*/three_way_comparison.json"))


def test_existing_result_is_valid():
    data = load_results(RESULT)
    report = analyze(data, iterations=200, seed=42)
    assert report["examples"] == data["examples"]
    assert report["examples"] > 0
    for name, metrics in report["models"].items():
        rows = data[name]["per_example"]
        expected_correct = sum(row["correct"] for row in rows)
        assert len(rows) == report["examples"]
        assert metrics["correct"] == expected_correct
        assert 0 <= metrics["correct"] <= report["examples"]


def test_rejects_inconsistent_margin(tmp_path):
    data = json.loads(RESULT.read_text())
    data["base"]["per_example"][0]["margin"] = 999
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="inconsistent margin"):
        load_results(path)


def test_rejects_misaligned_indices(tmp_path):
    data = json.loads(RESULT.read_text())
    data["sft"]["per_example"][0]["index"] = 999
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="different example indices"):
        load_results(path)


def test_wilson_and_paired_bootstrap():
    assert wilson_interval(0, 40)[0] == 0
    assert wilson_interval(40, 40)[1] == 1
    assert paired_bootstrap([False] * 20, [True] * 20, iterations=200) == [1, 1]
    assert paired_bootstrap([True] * 20, [False] * 20, iterations=200) == [-1, -1]
