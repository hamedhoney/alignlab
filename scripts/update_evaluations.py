import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

NOTEBOOK = ROOT / "notebooks/04_three_way_evaluation.ipynb"
SCORING = ROOT / "src/alignlab/evaluation/scoring.py"

EVALUATE = ROOT / ".github/workflows/kaggle-three-way-evaluate.yml"
PUBLISH = ROOT / ".github/workflows/kaggle-publish-three-way.yml"

SCORING_CODE = """
import math


MIN_PROMPT_TOKENS = 128


def tokenize_pair(pair):
    prefix = tokenizer.apply_chat_template(
        pair["prompt"],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    prompt_ids = tokenizer(
        prefix, add_special_tokens=False
    )["input_ids"]

    def encode_response(response):
        return tokenizer(
            response + (tokenizer.eos_token or ""),
            add_special_tokens=False,
        )["input_ids"]

    return prepare_preference_inputs(
        prompt_ids=prompt_ids,
        chosen_ids=encode_response(pair["chosen"]),
        rejected_ids=encode_response(pair["rejected"]),
        max_length=MAX_LENGTH,
        min_prompt_tokens=MIN_PROMPT_TOKENS,
    )


prepared_pairs = [tokenize_pair(pair) for pair in pairs]

print("Prepared preference pairs:", len(prepared_pairs))
print(
    "Truncated pairs:",
    sum(pair.truncated for pair in prepared_pairs),
)


def completion_logprob(pair, chosen):
    ids, labels = pair.model_inputs(chosen=chosen)

    input_ids = torch.tensor([ids], device="cuda:0")
    labels = torch.tensor([labels], device="cuda:0")

    with torch.inference_mode():
        logits = model(
            input_ids=input_ids,
            use_cache=False,
        ).logits

        targets = labels[:, 1:]
        mask = targets.ne(-100)

        completion_logits = logits[:, :-1][mask].float()
        completion_targets = targets[mask]

        token_logprobs = torch.log_softmax(
            completion_logits, dim=-1
        ).gather(
            -1, completion_targets.unsqueeze(-1)
        ).squeeze(-1)

        total = float(token_logprobs.sum().item())
        count = int(token_logprobs.numel())
        mean = total / count

    if not math.isfinite(total) or not math.isfinite(mean):
        raise RuntimeError("Nonfinite completion log probability")

    return {
        "mean": mean,
        "total": total,
        "tokens": count,
    }


def average(rows, key):
    if not rows:
        return None
    return sum(row[key] for row in rows) / len(rows)


def evaluate_active_adapter():
    rows = []
    start = time.perf_counter()

    for index, pair in enumerate(prepared_pairs):
        chosen = completion_logprob(pair, chosen=True)
        rejected = completion_logprob(pair, chosen=False)

        margin = chosen["mean"] - rejected["mean"]
        total_margin = chosen["total"] - rejected["total"]

        rows.append(
            {
                "index": index,
                "chosen_logprob": chosen["mean"],
                "rejected_logprob": rejected["mean"],
                "margin": margin,
                "correct": margin > 0,
                "tie": margin == 0,
                "chosen_total_logprob": chosen["total"],
                "rejected_total_logprob": rejected["total"],
                "total_margin": total_margin,
                "total_correct": total_margin > 0,
                "prompt_tokens": len(pair.prompt_ids),
                "chosen_tokens": chosen["tokens"],
                "rejected_tokens": rejected["tokens"],
                "original_prompt_tokens": pair.original_prompt_tokens,
                "original_chosen_tokens": pair.original_chosen_tokens,
                "original_rejected_tokens": pair.original_rejected_tokens,
                "prompt_truncated": pair.prompt_truncated,
                "chosen_truncated": pair.chosen_truncated,
                "rejected_truncated": pair.rejected_truncated,
                "truncated": pair.truncated,
            }
        )

        if (index + 1) % 10 == 0:
            print(f"Scored {index + 1}/{len(prepared_pairs)}")

    clean = [row for row in rows if not row["truncated"]]

    return {
        "preference_accuracy": average(rows, "correct"),
        "total_logprob_accuracy": average(rows, "total_correct"),
        "mean_margin": average(rows, "margin"),
        "mean_total_margin": average(rows, "total_margin"),
        "mean_chosen_logprob": average(rows, "chosen_logprob"),
        "mean_rejected_logprob": average(rows, "rejected_logprob"),
        "mean_chosen_total_logprob": average(
            rows, "chosen_total_logprob"
        ),
        "mean_rejected_total_logprob": average(
            rows, "rejected_total_logprob"
        ),
        "tie_rate": average(rows, "tie"),
        "mean_prompt_tokens": average(rows, "prompt_tokens"),
        "mean_chosen_tokens": average(rows, "chosen_tokens"),
        "mean_rejected_tokens": average(rows, "rejected_tokens"),
        "truncation": {
            "pair_rate": average(rows, "truncated"),
            "prompt_rate": average(rows, "prompt_truncated"),
            "chosen_rate": average(rows, "chosen_truncated"),
            "rejected_rate": average(rows, "rejected_truncated"),
            "untruncated_examples": len(clean),
            "untruncated_accuracy": average(clean, "correct"),
            "untruncated_mean_margin": average(clean, "margin"),
        },
        "evaluation_seconds": time.perf_counter() - start,
        "per_example": rows,
    }
"""

REPORT_FIELDS = """
    "scoring": "shared-context conditional completion log probability",
    "scoring_protocol": {
        "primary_metric": "mean_completion_logprob",
        "secondary_metric": "total_completion_logprob",
        "shared_prompt_context": True,
        "minimum_prompt_tokens": MIN_PROMPT_TOKENS,
        "prompt_truncation": "keep_end",
        "completion_truncation": "keep_start",
        "tie_policy": "count_as_incorrect",
        "quantization": "nf4_4bit",
        "dataset_fingerprint": getattr(heldout, "_fingerprint", None),
    },
"""


def replace_once(text: str, old: str, new: str) -> str:
    """Replace a unique marker or fail without guessing."""
    if text.count(old) != 1:
        raise RuntimeError(f"Expected one occurrence of {old!r}")
    return text.replace(old, new, 1)


def upgrade_notebook() -> dict:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    scoring = SCORING.read_text(encoding="utf-8")

    ast.parse(scoring)
    ast.parse(SCORING_CODE)

    scoring_cells = 0
    report_cells = 0

    for cell in notebook["cells"]:
        source = "".join(cell["source"])

        if cell["cell_type"] == "markdown":
            if source.startswith("## Conditional likelihood scoring"):
                cell["source"] = [
                    "## Shared-context conditional likelihood scoring\n",
                    "\n",
                    "Both responses receive identical prompt tokens.\n",
                    "Report mean and total completion log probability.\n",
                    "Track truncation and untruncated accuracy.\n",
                ]
            continue

        if cell["cell_type"] != "code":
            continue

        cell["outputs"] = []
        cell["execution_count"] = None

        if "def make_inputs(prompt_messages, response):" in source:
            updated = scoring + "\n\n" + SCORING_CODE
            ast.parse(updated)
            cell["source"] = updated.splitlines(keepends=True)
            scoring_cells += 1

        elif '"evaluation_schema_version": 2' in source:
            source = replace_once(
                source,
                '"evaluation_schema_version": 2',
                '"evaluation_schema_version": 3',
            )

            source = replace_once(
                source,
                '    "scoring": "mean conditional completion log probability per token",',
                REPORT_FIELDS.strip("\n"),
            )

            ast.parse(source)
            cell["source"] = source.splitlines(keepends=True)
            report_cells += 1

    if scoring_cells != 1 or report_cells != 1:
        raise RuntimeError(
            "Unexpected notebook structure. Expected exactly one scoring and one report cell."
        )

    return notebook


def upgrade_workflow(path: Path) -> str:
    source = path.read_text(encoding="utf-8")

    source = replace_once(
        source,
        "report.get('evaluation_schema_version') != 2",
        "report.get('evaluation_schema_version') != 3",
    )

    source = source.replace("schema v2", "schema v3")

    return source


def main() -> None:
    notebook = upgrade_notebook()
    evaluate = upgrade_workflow(EVALUATE)
    publish = upgrade_workflow(PUBLISH)

    NOTEBOOK.write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    EVALUATE.write_text(evaluate, encoding="utf-8")
    PUBLISH.write_text(publish, encoding="utf-8")

    print("Upgraded evaluation notebook to schema v3.")
    print("Updated evaluation workflow.")
    print("Updated publishing workflow.")
    print("Ready for GitHub Actions validation.")


if __name__ == "__main__":
    main()
