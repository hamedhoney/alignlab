import argparse
import json
from pathlib import Path

from alignlab.provenance import (
    verify_adapter,
    verify_lineage,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify AlignLab model provenance.")

    parser.add_argument(
        "--adapter",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--parent",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/lineage_report.json"),
    )

    args = parser.parse_args()

    try:
        if args.parent is None:
            report = verify_adapter(args.adapter)
        else:
            report = verify_lineage(
                args.parent,
                args.adapter,
            )
    except (OSError, ValueError, KeyError, TypeError) as error:
        report = {
            "passed": False,
            "error": str(error),
        }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
