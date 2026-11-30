import argparse
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "configs/dataset-revisions.json"

DATASETS = (
    "yahma/alpaca-cleaned",
    "trl-lib/ultrafeedback_binarized",
)


def resolve_revision(dataset_id: str) -> str:
    url = f"https://huggingface.co/api/datasets/{dataset_id}"

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "AlignLab/1.0"},
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        metadata = json.load(response)

    revision = metadata.get("sha", "")

    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError(f"Invalid revision for {dataset_id}: {revision}")

    return revision


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    if OUTPUT.exists() and not args.refresh:
        print("Dataset revisions already pinned.")
        print(OUTPUT.read_text(encoding="utf-8"))
        return

    revisions = {dataset_id: resolve_revision(dataset_id) for dataset_id in DATASETS}

    payload = {
        "schema_version": 1,
        "datasets": revisions,
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
