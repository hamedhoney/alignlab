import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_grpo_provenance import compare, reconstruct  # noqa: E402

from alignlab.data.integrity import DatasetRecord, build_manifest  # noqa: E402


def test_cross_format_overlap():
    records = [DatasetRecord([{"role": "user", "content": " WHAT  is 2? "}], "2")]
    result = compare([{"question": "What is 2?", "source_index": 7}], records)
    assert result["normalized_indices"] == [7]
    assert result["exact_indices"] == []


def test_reconstruct_order():
    records = [DatasetRecord("a", "1"), DatasetRecord("b", "2")]
    manifest = build_manifest(records, "example/data", "train", "a" * 40, 42, "train")
    assert reconstruct(manifest, records[::-1]) == records
    with pytest.raises(KeyError):
        reconstruct(manifest, records[:1])


def test_tampered_manifest():
    records = [DatasetRecord("a", "1")]
    manifest = build_manifest(records, "example/data", "train", "a" * 40, 42, "train")
    manifest["num_examples"] = 2
    with pytest.raises(ValueError, match="Invalid historical manifest"):
        reconstruct(manifest, records)
