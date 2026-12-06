"""Stage the versioned V2 reasoning baseline without changing V1."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

from stage_grpo_baseline import ROOT, build


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inline_source(path):
    """Inline reward modules after removing package-local imports."""
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines(keepends=True)
    for node in ast.parse(source).body:
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("alignlab."):
            for index in range(node.lineno - 1, node.end_lineno):
                lines[index] = "\n"
    return "".join(lines)


def stage_v2(output, run_id):
    build(output, run_id)
    notebook_path = output / "grpo_baseline.ipynb"
    report_path = output / "stage_report.json"
    notebook = json.loads(notebook_path.read_text())
    report = json.loads(report_path.read_text())
    reward_dir = ROOT / "src/alignlab/rewards"
    files = [
        reward_dir / name for name in ("answer_parser.py", "math_rewards.py", "math_rewards_v2.py")
    ]
    config = ROOT / "configs/grpo-rewards-v2.json"
    inventory = {str(path.relative_to(ROOT)): sha256(path) for path in [*files, config]}
    runtime = "".join(notebook["cells"][-1]["source"])
    old = "actual = parse_answer(text)"
    if runtime.count(old) != 1 or "BATCH_SIZE = 4" not in runtime:
        raise ValueError("Unexpected baseline runtime; refusing to restage")
    runtime = runtime.replace(old, "actual = parse_answer_v2(text)")
    runtime = runtime.replace("PREFLIGHT = globals().get('PREFLIGHT', False)", "PREFLIGHT = False")
    runtime = runtime.replace(
        "run_id=RUN_ID, selection_fingerprint=SELECTION,",
        (
            "reward_id=REWARD_ID, reward_inventory=REWARD_INVENTORY,\n"
            "                run_id=RUN_ID, selection_fingerprint=SELECTION,"
        ),
    )
    if runtime.count("reward_id=REWARD_ID") != 2:
        raise ValueError("Expected partial and final report provenance fields")
    prefix = "\n".join(inline_source(path) for path in files[1:])
    prefix += "\nREWARD_ID = 'math-correctness-v2'\n"
    prefix += f"REWARD_INVENTORY = {inventory!r}\n"
    prefix += "assert score_completion_v2('**Final answer: 6**', '6').correct\n"
    prefix += "assert not score_completion_v2('Final answer: 6 or 7', '6').correct\n"
    code = prefix + runtime
    compile(code, "baseline-v2", "exec")
    notebook["cells"][-1]["source"] = code.splitlines(keepends=True)
    notebook_path.write_text(json.dumps(notebook, indent=1) + "\n")
    report.update(
        reward_id="math-correctness-v2",
        reward_inventory=inventory,
        batch_size=4,
        planned_completions=5000,
        official_test_used=False,
        notebook_sha256=sha256(notebook_path),
    )
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    stage_v2(args.output, args.run_id)
