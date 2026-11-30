import argparse
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "configs/model-revisions.json"

MODELS = ("Qwen/Qwen3-1.7B",)


def resolve_revision(model_id: str) -> str:
    request = urllib.request.Request(
        f"https://huggingface.co/api/models/{model_id}",
        headers={"User-Agent": "AlignLab/1.0"},
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        metadata = json.load(response)

    revision = metadata.get("sha", "")

    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError(f"Invalid revision for {model_id}: {revision}")

    return revision


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    if OUTPUT.exists() and not args.refresh:
        print(OUTPUT.read_text(encoding="utf-8"))
        return

    payload = {
        "schema_version": 1,
        "models": {model_id: resolve_revision(model_id) for model_id in MODELS},
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
