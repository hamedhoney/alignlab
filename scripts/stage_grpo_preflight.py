"""Stage an isolated throughput experiment without changing the full kernel."""

import argparse
import hashlib
import json
from pathlib import Path

from stage_grpo_baseline import build


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    build(args.output, args.run_id)
    notebook = args.output / "grpo_baseline.ipynb"
    metadata = args.output / "kernel-metadata.json"
    report = args.output / "stage_report.json"
    data = json.loads(notebook.read_text())
    cell = data["cells"][-1]
    code = "PREFLIGHT = True\n" + "".join(cell["source"])
    compile(code, "preflight", "exec")
    cell["source"] = code.splitlines(True)
    notebook.write_text(json.dumps(data, indent=1) + "\n")
    meta = json.loads(metadata.read_text())
    meta.update(id="hamedhani/alignlab-grpo-preflight", title="AlignLab GRPO Preflight")
    metadata.write_text(json.dumps(meta, indent=2) + "\n")
    payload = json.loads(report.read_text())
    payload.update(
        kernel_id=meta["id"],
        preflight=True,
        planned_completions=240,
        notebook_sha256=hashlib.sha256(notebook.read_bytes()).hexdigest(),
        metadata_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(),
    )
    report.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
