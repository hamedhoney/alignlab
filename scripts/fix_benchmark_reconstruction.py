import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "scripts/prepare_dpo_dataset.py"

MARKER = "# ALIGNLAB_BENCHMARK_IDENTITY_V1"

OLD_SELECTION = """
    benchmark_rows = test_source.select(
        benchmark["selected_indices"]
    )
"""

NEW_SELECTION = """
    # ALIGNLAB_BENCHMARK_IDENTITY_V1
    benchmark_rows = test_source.shuffle(
        seed=benchmark["seed"]
    ).select(
        benchmark["selected_indices"]
    )
"""

VERIFICATION = """

    if len(benchmark_rows) != benchmark["selected_count"]:
        raise RuntimeError("Benchmark example count mismatch")

    for field in ("prompt_hashes", "record_hashes"):
        expected = benchmark[field]
        actual = benchmark_manifest[field]

        if actual != expected:
            raise RuntimeError(
                f"Benchmark identity mismatch: {field}"
            )

    print("Benchmark identity verified.")
    print("Ordered prompt fingerprints: matched")
    print("Ordered record fingerprints: matched")
    print("Benchmark examples:", len(benchmark_rows))
"""


def main():
    """Apply the benchmark reconstruction correction."""
    source = TARGET.read_text(encoding="utf-8")

    if MARKER in source:
        print("Benchmark reconstruction already updated.")
        return

    tree = ast.parse(source)

    selections = []
    manifests = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue

        names = [target.id for target in node.targets if isinstance(target, ast.Name)]

        if "benchmark_rows" in names:
            selections.append(node)

        if "benchmark_manifest" in names:
            manifests.append(node)

    if len(selections) != 1:
        raise RuntimeError("Expected exactly one benchmark_rows assignment")

    if len(manifests) != 1:
        raise RuntimeError("Expected exactly one benchmark_manifest assignment")

    selection = selections[0]
    manifest = manifests[0]

    if selection.lineno >= manifest.lineno:
        raise RuntimeError("Unexpected benchmark execution order")

    if not isinstance(selection.value, ast.Call):
        raise RuntimeError("Unexpected benchmark selection")

    expected_selection = ast.parse(
        'benchmark_rows = test_source.select(benchmark["selected_indices"])'
    ).body[0]

    if ast.dump(selection) != ast.dump(expected_selection):
        raise RuntimeError("Unexpected original benchmark selection expression")

    lines = source.splitlines(keepends=True)

    lines[manifest.end_lineno : manifest.end_lineno] = [VERIFICATION]

    lines[selection.lineno - 1 : selection.end_lineno] = [NEW_SELECTION.lstrip("\n")]

    updated = "".join(lines)

    ast.parse(updated)

    TARGET.write_text(updated, encoding="utf-8")

    print("Updated:", TARGET)
    print("Seeded benchmark reconstruction enabled.")
    print("Exact ordered fingerprint verification enabled.")
    print("Contamination checks preserved.")
    print("Python syntax validation passed.")


if __name__ == "__main__":
    main()
