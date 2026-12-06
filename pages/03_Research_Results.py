"""Read-only dashboard for the research SFT and DPO study."""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from alignlab.dashboard import load_json, sha256_file, verify_inventory  # noqa: E402

st.set_page_config(page_title="AlignLab Research Results", layout="wide")
st.title("Research results")
st.caption("Qwen3-1.7B · SFT and DPO · Read-only repository artifacts")


def report(path):
    """Load a report and reject failed inventories when present."""
    path = ROOT / path
    data = load_json(path)
    if data.get("passed") is False:
        raise ValueError(f"Failed report: {path.name}")
    audit = verify_inventory(path.parent)
    if audit["status"] == "failed":
        raise ValueError(f"Artifact inventory mismatch: {path.parent}")
    return data


def table(rows):
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


try:
    registry = report("configs/model-registry.json")["models"]
    sweep = report("results/dpo-comparison/sft-research/comparison.json")
    dynamics = report("results/dpo-dynamics/sft-research/dynamics.json")
    seeds = report("results/dpo-replications/sft-research/comparison/comparison.json")
    provenance = report("results/dpo-seed-provenance/audit.json")
    duration_paths = sorted(
        (ROOT / "results/dpo-profiles/sft-research/extended").glob("comparison-*/comparison.json")
    )
    duration_path = st.sidebar.selectbox("Duration report", duration_paths)
    duration = report(duration_path)
    paths = sorted((ROOT / "results/five-model").glob("*/statistics.json"))
    selected = st.sidebar.selectbox("Held-out report", paths)
    stats = report(selected)
    runtime_path = selected.parent / "five_model_evaluation.json"
    runtime = report(runtime_path)
    if sha256_file(runtime_path) != stats["runtime_report_sha256"]:
        raise ValueError("Held-out runtime report fingerprint mismatch")
    if runtime["run_id"] != stats["run_id"]:
        raise ValueError("Held-out run identity mismatch")
except (OSError, ValueError, KeyError, TypeError) as exc:
    st.error(f"Research artifacts unavailable or inconsistent: {exc}")
    st.stop()

trials = sweep["ranked_trials"]
# The baseline appears in all three studies; count it only once.
runs = {r["run_id"]: r for r in trials + duration["runs"] + seeds["runs"]}
cols = st.columns(4)
cols[0].metric("DPO experiments", len(runs))
cols[1].metric(
    "DPO training hours", f"{sum(r['runtime_seconds'] for r in runs.values()) / 3600:.2f}"
)
cols[2].metric("Held-out models", len(stats["models"]))
cols[3].metric("Significant comparisons", sum(r["holm_p"] < 0.05 for r in stats["comparisons"]))

held, hyper, curves, replication, lineage = st.tabs(
    ["Held-out evaluation", "Hyperparameters", "Training dynamics", "Reproducibility", "Provenance"]
)
with held:
    rows = [
        {
            "Model": k,
            "Accuracy (%)": v["accuracy"] * 100,
            "Lower": v["ci95"][0] * 100,
            "Upper": v["ci95"][1] * 100,
            "Total score accuracy (%)": v["total_accuracy"] * 100,
        }
        for k, v in stats["models"].items()
    ]
    df = pd.DataFrame(rows)
    df["Plus"] = df["Upper"] - df["Accuracy (%)"]
    df["Minus"] = df["Accuracy (%)"] - df["Lower"]
    fig = px.scatter(df, x="Accuracy (%)", y="Model", error_x="Plus", error_x_minus="Minus")
    st.plotly_chart(fig, use_container_width=True)
    table(rows)
    st.subheader("Paired comparisons")
    pairs = [
        {
            "A": r["a"],
            "B": r["b"],
            "Difference (pp)": r["difference"] * 100,
            "Lower (pp)": r["ci95"][0] * 100,
            "Upper (pp)": r["ci95"][1] * 100,
            "B wins": r["wins"],
            "A wins": r["losses"],
            "McNemar p": r["p"],
            "Holm p": r["holm_p"],
        }
        for r in stats["comparisons"]
    ]
    table(pairs)
    st.caption("Pairwise intervals are unadjusted; significance uses Holm-adjusted p-values.")
    st.caption("Conditional likelihood ranking is not human generation quality or equivalence.")
    st.caption(f"Common untruncated pairs: {stats['untruncated_count']}")
with hyper:
    df = pd.DataFrame(trials)
    df["Accuracy (%)"] = df["reward_accuracy"] * 100
    st.plotly_chart(
        px.scatter(
            df, x="runtime_minutes", y="Accuracy (%)", color="pareto_optimal", hover_name="trial_id"
        ),
        use_container_width=True,
    )
    table(
        df[
            [
                "rank",
                "trial_id",
                "learning_rate",
                "beta",
                "Accuracy (%)",
                "beta_normalized_margin",
                "runtime_minutes",
                "pareto_optimal",
            ]
        ]
    )
    st.caption("Single-seed validation sweep; raw loss is not comparable across beta values.")
with curves:
    split = st.radio("Curve", ["validation_curve", "training_curve", "gradient_curve"])
    rows = [{**point, "Run": run["run_id"]} for run in dynamics["runs"] for point in run[split]]
    df = pd.DataFrame(rows)
    metric = st.selectbox("Metric", [c for c in df.columns if c not in {"step", "Run"}])
    st.plotly_chart(px.line(df, x="step", y=metric, color="Run"), use_container_width=True)
    table(
        [
            {
                k: r[k]
                for k in (
                    "run_id",
                    "peak_accuracy",
                    "peak_steps",
                    "final_accuracy",
                    "peak_to_final_pp",
                    "checkpoint_availability",
                )
            }
            for r in dynamics["runs"]
        ]
    )
    st.subheader("Training budget")
    table(duration["runs"])
    st.caption(
        "Training budget changes the learning-rate schedule; retained weights are unverified."
    )
with replication:
    cols = st.columns(3)
    cols[0].metric("Validation mean", f"{seeds['mean_accuracy_percent']:.2f}%")
    cols[1].metric("Validation sample SD", f"{seeds['sample_sd_pp']:.2f} pp")
    cols[2].metric("Held-out sample SD", f"{stats['seed_sd'] * 100:.2f} pp")
    rows = [
        {
            "Seed": str(r["seed"]),
            "Validation reward": r["reward_accuracy"] * 100,
            "Held-out preference": stats["models"][f"dpo-research-seed-{r['seed']}"]["accuracy"]
            * 100,
        }
        for r in seeds["runs"]
    ]
    st.plotly_chart(
        px.bar(
            pd.DataFrame(rows),
            x="Seed",
            y=["Validation reward", "Held-out preference"],
            barmode="group",
            labels={"value": "Accuracy (%)"},
        ),
        use_container_width=True,
    )
    st.caption("Different metrics and datasets; three seeds provide descriptive variability only.")
with lineage:
    table(
        [
            {
                "Model": k,
                "Method": v["method"],
                "Status": v["status"],
                "Parent": v.get("parent"),
                "Revision": v.get("revision"),
                "Distributed": v.get("distribution_verified"),
                "Adapter fingerprint": v.get("adapter_fingerprint"),
            }
            for k, v in registry.items()
        ]
    )
    st.subheader("Dataset equivalence audit")
    st.json(provenance)
    st.subheader("Held-out contamination and lineage")
    st.json(runtime["contamination_audit"])
    st.json(runtime["lineage"])
    st.caption("Exact hash checks do not exclude semantic or pretraining contamination.")
    st.caption("Report hash consistency is not a fresh remote model verification.")
