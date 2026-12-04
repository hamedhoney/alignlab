"""Generate a CPU-only DPO training profile plan."""

import argparse
import json
from pathlib import Path

from alignlab.evaluation.dpo_profiles import build_plan
from alignlab.evaluation.dpo_sweep import DPOSweep

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", default="sft-research", choices=["sft-research"])
    parser.add_argument("--profile", choices=["extended", "research", "full"], required=True)
    args = parser.parse_args()
    comparison = ROOT / "results/dpo-comparison" / args.parent / "comparison.json"
    profiles = json.loads((ROOT / "configs/dpo-profiles.json").read_text(encoding="utf-8"))
    plan = build_plan(
        profiles,
        json.loads(comparison.read_text(encoding="utf-8")),
        DPOSweep.load(),
        args.profile,
        args.parent,
    )
    output = ROOT / "results/dpo-profile-plans" / args.parent / args.profile / "plan.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
