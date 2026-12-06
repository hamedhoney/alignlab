"""Verify and rescore frozen preflight outputs on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from alignlab.rewards.math_rewards import score_completion
from alignlab.rewards.math_rewards_v2 import score_completion_v2

SELECTION = "eb3d90816a758f8f59ef19903b3506391e1cc41447438a7c6e213774b9ee8250"
AUDIT = "b4d34e877b5fbd5e6d7050f449900a54afcaa669a5cc7a61725fde846ebb0680"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(value):
    data = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()
    return hashlib.sha256(data).hexdigest()


def metrics(rows, version):
    groups = [[c[version]["reward"] for c in row["completions"]] for row in rows]
    return dict(
        greedy_accuracy=mean(g[0] for g in groups),
        sampled_pass1=mean(sum(g[1:]) / 4 for g in groups),
        pass4=mean(any(g[1:]) for g in groups),
        mixed_rate=mean(0 < sum(g[1:]) < 4 for g in groups),
        extraction_rate=mean(c[version]["parseable"] for row in rows for c in row["completions"]),
    )


def rescore(source, selection_dir):
    inventory = load(selection_dir / "artifact_inventory.json")
    for name, expected in inventory.items():
        require(digest(selection_dir / name) == expected, "Dataset inventory mismatch")
    selection = load(selection_dir / "selection.json")
    require(selection.pop("selection_fingerprint") == SELECTION, "Selection identity")
    require(fingerprint(selection) == SELECTION, "Selection fingerprint")
    manifest = load(selection_dir / "manifests/validation.json")
    require(
        manifest.pop("manifest_fingerprint") == selection["manifests"]["validation"],
        "Manifest identity",
    )
    require(fingerprint(manifest) == selection["manifests"]["validation"], "Manifest hash")
    records = load(selection_dir / "validation.json")
    require(fingerprint(records) == manifest["content_fingerprint"], "Content hash")
    require(len(records) == 200, "Validation count")
    answers = {r["record_hash"]: r["answer"] for r in records[:8]}
    require(len(answers) == 8, "Duplicate records")
    reports = {}
    for name in ["grpo_preflight", "performance"] + [
        f"{model}-batch-{batch}" for model in ("qwen3-base", "sft-research") for batch in (1, 2, 4)
    ]:
        path = source / f"{name}.json"
        require(digest(path) == path.with_suffix(".sha256").read_text().strip(), name)
        reports[name] = load(path)
    parent = reports.pop("grpo_preflight")
    reports.pop("performance")
    require(parent["passed"] is True and parent["preflight"] is True, "Preflight status")
    output = {}
    for name, report in reports.items():
        for key, expected in [
            ("selection_fingerprint", SELECTION),
            ("audit_fingerprint", AUDIT),
            ("run_id", parent["run_id"]),
        ]:
            require(report[key] == expected and parent[key] == expected, key)
        require(report["complete"] is True, "Incomplete report")
        require(name == f"{report['model']}-batch-{report['batch_size']}", "Identity")
        rows = report["rows"]
        require([r["record_hash"] for r in rows] == list(answers), "Record order")
        for row in rows:
            require(len(row["completions"]) == 5, "Completion count")
            for c in row["completions"]:
                for version, scorer in [("v1", score_completion), ("v2", score_completion_v2)]:
                    result = scorer(c["text"], answers[row["record_hash"]])
                    c[version] = vars(result)
                require(c["reward"] == c["v1"]["reward"], "V1 reward mismatch")
                require(c["parseable"] == c["v1"]["parseable"], "V1 parser mismatch")
        output[name] = {"v1": metrics(rows, "v1"), "v2": metrics(rows, "v2"), "rows": rows}
    return {
        "schema_version": 1,
        "run_id": parent["run_id"],
        "selection_fingerprint": SELECTION,
        "audit_fingerprint": AUDIT,
        "completions": 240,
        "results": output,
        "passed": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = rescore(args.source, args.selection)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, report in result["results"].items():
        print(name, report["v1"], report["v2"])


if __name__ == "__main__":
    main()
