import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "src"))

from alignlab.dashboard import (  # noqa: E402
    EVALUATION_PATH,
    RESULTS,
    context_rows,
    discover_reports,
    error_rows,
    evaluation_rows,
    load_json,
    load_registry,
    registry_rows,
    resolve_lineage,
    statistical_rows,
    summarize_selection,
    verify_inventory,
)

st.set_page_config(
    page_title="AlignLab",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORS = {
    "BASE": "#94A3B8",
    "SFT": "#38BDF8",
    "DPO": "#2DD4BF",
}


def show_table(rows):
    """Display structured records."""
    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
    )


def optional_json(path):
    """Load an optional report."""
    try:
        return load_json(path)
    except (OSError, ValueError) as exc:
        st.info(f"Report unavailable: {path.name}")
        st.caption(str(exc))
        return None


def select_report(reports, label):
    """Select a discovered experiment report."""
    if not reports:
        st.info("No matching experiment reports are available.")
        return None

    labels = [item["path"].relative_to(ROOT).as_posix() for item in reports]

    index = st.selectbox(
        label,
        options=range(len(reports)),
        format_func=lambda value: labels[value],
    )

    selected = reports[index]

    st.caption(labels[index])

    return selected


def show_limitations(report):
    """Display reported experimental limitations."""
    limitations = report.get("limitations", [])

    if limitations:
        with st.expander("Methodological limitations"):
            for limitation in limitations:
                st.write(f"- {limitation}")


def show_inventory(directory):
    """Display local artifact consistency checks."""
    verification = verify_inventory(directory)

    if verification["status"] == "unavailable":
        st.caption("Artifact inventory not available.")

    elif verification["passed"]:
        st.success("Recorded artifact hashes match.")

    else:
        st.error("Artifact inventory verification failed.")

    with st.expander("Artifact fingerprints"):
        show_table(verification["files"])


def accuracy_chart(rows):
    """Render model preference accuracy."""
    frame = pd.DataFrame(rows)

    figure = px.bar(
        frame,
        x="Model",
        y="Preference accuracy",
        color="Model",
        color_discrete_map=COLORS,
        text="Preference accuracy",
    )

    figure.update_traces(
        texttemplate="%{y:.1%}",
        textposition="outside",
    )

    figure.update_yaxes(
        tickformat=".0%",
        range=[0, 1.05],
    )

    figure.update_layout(
        showlegend=False,
        height=380,
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
    )


def overview_page():
    """Display the project overview."""
    st.title("AlignLab")
    st.caption("Reproducible LLM alignment, evaluation, and experiment provenance")

    try:
        models = load_registry()
    except (OSError, ValueError):
        models = {}

    evaluation = optional_json(EVALUATION_PATH)

    columns = st.columns(4)

    columns[0].metric(
        "Base model",
        "Qwen3-1.7B",
    )

    columns[1].metric(
        "Registered models",
        len(models),
    )

    columns[2].metric(
        "Verified adapters",
        sum(model.get("status") == "verified" for model in models.values()),
    )

    columns[3].metric(
        "Evaluation pairs",
        evaluation["examples"] if evaluation else "Unavailable",
    )

    st.divider()

    if evaluation:
        st.subheader("Model preference accuracy")

        rows = evaluation_rows(evaluation)

        accuracy_chart(rows)

        show_table(rows)

        selection = evaluation.get(
            "evaluation_selection",
            {},
        )

        st.caption(f"Benchmark: {selection.get('benchmark_id', 'Unknown')}")

        st.caption(
            "These results belong to the adapters used in the "
            "recorded evaluation, not necessarily the newest registry models."
        )

        with st.expander("Evaluation provenance"):
            st.json(
                {
                    key: value
                    for key, value in evaluation.items()
                    if key not in {"base", "sft", "dpo"}
                }
            )

    st.divider()

    st.subheader("Research pipeline")

    st.code(
        "Pinned base model\n"
        "    ↓\n"
        "QLoRA supervised fine-tuning\n"
        "    ↓\n"
        "Direct preference optimization\n"
        "    ↓\n"
        "Contamination-controlled evaluation\n"
        "    ↓\n"
        "Statistical analysis and diagnostics",
        language=None,
    )

    st.info(
        "This dashboard reads existing artifacts. "
        "It does not perform model inference or GPU training."
    )


def registry_page():
    """Display registered models and their ancestry."""
    st.title("Model Registry")

    try:
        models = load_registry()
    except (OSError, ValueError) as exc:
        st.error(str(exc))
        return

    rows = registry_rows(models)

    show_table(rows)

    if not models:
        return

    frame = pd.DataFrame(rows)

    counts = frame.groupby("Status").size().reset_index(name="Models")

    figure = px.bar(
        counts,
        x="Status",
        y="Models",
        color="Status",
        text="Models",
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
    )

    selected = st.selectbox(
        "Inspect model",
        sorted(models),
    )

    model = models[selected]

    st.subheader("Model lineage")

    try:
        lineage = resolve_lineage(models, selected)

        st.code(
            " → ".join(lineage),
            language=None,
        )

    except ValueError as exc:
        st.error(str(exc))

    columns = st.columns(3)

    columns[0].metric(
        "Method",
        model.get("method", "Unknown"),
    )

    columns[1].metric(
        "Status",
        model.get("status", "Unknown"),
    )

    columns[2].metric(
        "Training examples",
        model.get("training_examples", "N/A"),
    )

    if model.get("repository"):
        st.link_button(
            "Hugging Face repository",
            "https://huggingface.co/" + model["repository"],
        )

    if model.get("kaggle_dataset"):
        st.link_button(
            "Kaggle adapter dataset",
            "https://www.kaggle.com/datasets/" + model["kaggle_dataset"],
        )

    st.subheader("Registered metadata")
    st.json(model)


def statistics_page():
    """Display paired statistical model comparisons."""
    st.title("Statistical Evaluation")

    reports = discover_reports(
        "statistics.json",
        "paired_statistical_evaluation",
    )

    selected = select_report(
        reports,
        "Statistical report",
    )

    if selected is None:
        return

    report = selected["data"]

    st.caption(f"Benchmark: {report['benchmark_id']} | Examples: {report['examples']}")

    columns = st.columns(3)

    for column, (name, model) in zip(
        columns,
        report["models"].items(),
        strict=True,
    ):
        column.metric(
            name.upper(),
            f"{model['accuracy']:.2%}",
        )

    st.subheader("Accuracy confidence intervals")

    figure = go.Figure()

    for name, model in report["models"].items():
        interval = model["confidence_interval"]
        accuracy = model["accuracy"]

        figure.add_trace(
            go.Scatter(
                x=[accuracy * 100],
                y=[name.upper()],
                mode="markers",
                marker={
                    "size": 12,
                    "color": COLORS.get(name.upper()),
                },
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": [100 * (interval["upper"] - accuracy)],
                    "arrayminus": [100 * (accuracy - interval["lower"])],
                },
                name=name.upper(),
            )
        )

    figure.update_layout(
        xaxis_title="Preference accuracy (%)",
        showlegend=False,
        height=300,
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
    )

    st.subheader("Paired accuracy differences")

    rows = statistical_rows(report)

    frame = pd.DataFrame(rows)

    figure = go.Figure(
        go.Scatter(
            x=frame["Difference (pp)"],
            y=frame["Comparison"],
            mode="markers",
            marker={"size": 12},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": (frame["Upper CI (pp)"] - frame["Difference (pp)"]),
                "arrayminus": (frame["Difference (pp)"] - frame["Lower CI (pp)"]),
            },
        )
    )

    figure.add_vline(
        x=0,
        line_dash="dash",
        line_color="#94A3B8",
    )

    figure.update_layout(
        xaxis_title="Accuracy difference (percentage points)",
        height=320,
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
    )

    show_table(rows)

    st.caption("Positive differences favor the second model. P-values use Holm correction.")

    show_limitations(report)
    show_inventory(selected["path"].parent)


def errors_page():
    """Display scoring bias and model error diagnostics."""
    st.title("Evaluation Error Analysis")

    reports = discover_reports(
        "error_analysis.json",
        "preference_error_analysis",
    )

    selected = select_report(
        reports,
        "Error analysis report",
    )

    if selected is None:
        return

    report = selected["data"]

    rows = error_rows(report)

    frame = pd.DataFrame(rows)

    st.subheader("Scoring-method comparison")

    figure = px.bar(
        frame,
        x="Model",
        y=["Mean-token accuracy", "Total accuracy"],
        barmode="group",
    )

    figure.update_yaxes(
        tickformat=".0%",
        range=[0, 1],
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
    )

    st.subheader("Response-length preference")

    figure = px.bar(
        frame,
        x="Model",
        y=[
            "Mean-token shorter rate",
            "Total shorter rate",
        ],
        barmode="group",
    )

    figure.update_yaxes(
        tickformat=".0%",
        range=[0, 1],
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
    )

    show_table(rows)

    st.subheader("Correctness patterns")

    shared = report["shared_errors"]

    patterns = [
        {
            "Pattern": pattern,
            "Examples": value["count"],
        }
        for pattern, value in shared["patterns"].items()
    ]

    figure = px.bar(
        pd.DataFrame(patterns),
        x="Pattern",
        y="Examples",
        text="Examples",
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
    )

    st.caption("Pattern order: Base, SFT, DPO. 1 indicates correct preference prediction.")

    columns = st.columns(2)

    columns[0].metric(
        "All models correct",
        shared["all_correct_count"],
    )

    columns[1].metric(
        "All models incorrect",
        shared["all_incorrect_count"],
    )

    csv_path = selected["path"].parent / "per_example.csv"

    if csv_path.is_file():
        st.subheader("Example explorer")

        examples = pd.read_csv(
            csv_path,
            dtype={"correctness_pattern": str},
        )

        examples["correctness_pattern"] = examples["correctness_pattern"].str.zfill(3)

        model = st.selectbox(
            "Model scoring margin",
            ["base", "sft", "dpo"],
        )

        pattern = st.selectbox(
            "Correctness pattern",
            ["All", *sorted(examples["correctness_pattern"].unique())],
        )

        if pattern != "All":
            examples = examples[examples["correctness_pattern"] == pattern]

        figure = px.scatter(
            examples,
            x="length_difference",
            y=f"{model}_margin",
            color="truncated",
            hover_data=["index"],
        )

        figure.add_hline(
            y=0,
            line_dash="dash",
        )

        st.plotly_chart(
            figure,
            use_container_width=True,
        )

        st.dataframe(
            examples,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download filtered examples",
            examples.to_csv(index=False),
            file_name="alignlab_examples.csv",
            mime="text/csv",
        )

    show_limitations(report)
    show_inventory(selected["path"].parent)


def diagnostics_page():
    """Display recorded training diagnostics."""
    st.title("Training Diagnostics")

    reports = discover_reports("diagnostics.json")

    selected = select_report(
        reports,
        "Training diagnostics report",
    )

    if selected is None:
        return

    report = selected["data"]

    st.caption(str(report.get("run_id", "Recorded experiment")))

    curves = report.get("curves", {})

    if isinstance(curves, dict):
        for name, observations in curves.items():
            if not isinstance(observations, list):
                continue

            if not observations:
                continue

            if not isinstance(observations[0], dict):
                continue

            frame = pd.DataFrame(observations)

            if "step" not in frame.columns:
                continue

            numeric = [
                column
                for column in frame.select_dtypes(include="number").columns
                if column != "step"
            ]

            if not numeric:
                continue

            st.subheader(name.replace("_", " ").title())

            metric = st.selectbox(
                "Metric",
                numeric,
                key=f"metric-{name}",
            )

            figure = px.line(
                frame,
                x="step",
                y=metric,
                markers=True,
            )

            st.plotly_chart(
                figure,
                use_container_width=True,
            )

    markdown = selected["path"].parent / "diagnostics.md"

    if markdown.is_file():
        st.subheader("Diagnostic report")

        st.markdown(markdown.read_text(encoding="utf-8"))

    with st.expander("Structured diagnostics"):
        st.json(report)

    show_limitations(report)
    show_inventory(selected["path"].parent)


def integrity_page():
    """Display frozen dataset contamination audits."""
    st.title("Dataset Integrity")

    reports = discover_reports(
        "selection.json",
        "frozen_dpo_selection",
    )

    selected = select_report(
        reports,
        "Frozen dataset selection",
    )

    if selected is None:
        return

    selection = selected["data"]

    summary = summarize_selection(selection)

    columns = st.columns(4)

    columns[0].metric(
        "Training examples",
        summary["training_examples"],
    )

    columns[1].metric(
        "Validation examples",
        summary["validation_examples"],
    )

    columns[2].metric(
        "Passed audits",
        f"{summary['passed_audits']}/{summary['audit_count']}",
    )

    columns[3].metric(
        "Parent",
        summary["parent"],
    )

    if summary["passed"]:
        st.success("All recorded exact-match contamination checks passed.")

    else:
        st.error("Recorded contamination audit failed.")

    show_table(selection["audits"])

    st.subheader("Dataset provenance")

    st.json(
        {
            key: selection[key]
            for key in (
                "dataset_id",
                "dataset_revision",
                "source_split",
                "benchmark_id",
                "benchmark_selection_fingerprint",
                "selection_fingerprint",
                "seed",
                "parent",
            )
        }
    )

    show_inventory(selected["path"].parent)

    st.caption(
        "Exact-match checks do not establish absence "
        "of semantic or base-model pretraining contamination."
    )


def sweep_page():
    """Display planned and completed DPO experiments."""
    st.title("DPO Hyperparameter Sweep")

    config = optional_json(ROOT / "configs/dpo-sweep.json")

    if config:
        st.subheader("Planned configurations")

        rows = []

        for trial, overrides in config["trials"].items():
            settings = {
                **config["defaults"],
                **overrides,
            }

            rows.append(
                {
                    "Trial": trial,
                    "Learning rate": settings["learning_rate"],
                    "Beta": settings["beta"],
                    "Steps": settings["max_steps"],
                }
            )

        show_table(rows)

    reports = discover_reports(
        "comparison.json",
        "dpo_hyperparameter_comparison",
    )

    if not reports:
        st.info(
            "No completed DPO sweep comparison is available. GPU experiments may remain deferred."
        )

        return

    selected = select_report(
        reports,
        "DPO comparison",
    )

    if selected is None:
        return

    report = selected["data"]

    trials = report["ranked_trials"]

    frame = pd.DataFrame(trials)

    columns = st.columns(3)

    columns[0].metric(
        "Completed trials",
        report["trial_count"],
    )

    columns[1].metric(
        "Provisional best",
        report["provisional_best_trial"],
    )

    columns[2].metric(
        "Selected trial",
        report["selected_trial"] or "Pending",
    )

    figure = px.bar(
        frame,
        x="trial_id",
        y="reward_accuracy",
        color="beta",
        hover_data=[
            "learning_rate",
            "beta_normalized_margin",
        ],
    )

    figure.update_yaxes(tickformat=".0%")

    st.plotly_chart(
        figure,
        use_container_width=True,
    )

    figure = px.scatter(
        frame,
        x="runtime_minutes",
        y="reward_accuracy",
        color="pareto_optimal",
        hover_name="trial_id",
        size="optimizer_steps",
    )

    figure.update_yaxes(tickformat=".0%")

    st.plotly_chart(
        figure,
        use_container_width=True,
    )

    show_table(trials)
    show_limitations(report)
    show_inventory(selected["path"].parent)


def context_page():
    """Display context-length sensitivity results."""
    st.title("Context Length Sensitivity")

    reports = discover_reports(
        "*.json",
        "context_length_sensitivity",
    )

    selected = select_report(
        reports,
        "Context sensitivity experiment",
    )

    if selected is None:
        return

    report = selected["data"]

    frame = pd.DataFrame(context_rows(report))

    metrics = [
        "Accuracy",
        "Total accuracy",
        "Truncation rate",
        "Runtime (seconds)",
        "Pairs per second",
    ]

    metric = st.selectbox(
        "Evaluation metric",
        metrics,
    )

    figure = px.line(
        frame,
        x="Context length",
        y=metric,
        color="Model",
        color_discrete_map=COLORS,
        markers=True,
    )

    if metric in {
        "Accuracy",
        "Total accuracy",
        "Truncation rate",
    }:
        figure.update_yaxes(
            tickformat=".0%",
        )

    st.plotly_chart(
        figure,
        use_container_width=True,
    )

    show_table(frame.to_dict("records"))

    with st.expander("Experiment identity"):
        st.json(report.get("identity", {}))

    show_limitations(report)


PAGES = {
    "Overview": overview_page,
    "Model Registry": registry_page,
    "Statistical Evaluation": statistics_page,
    "Error Analysis": errors_page,
    "Training Diagnostics": diagnostics_page,
    "Dataset Integrity": integrity_page,
    "DPO Sweep": sweep_page,
    "Context Sensitivity": context_page,
}

st.sidebar.title("🧪 AlignLab")

st.sidebar.caption("LLM alignment research platform")

page = st.sidebar.radio(
    "Navigation",
    list(PAGES),
    label_visibility="collapsed",
)

st.sidebar.divider()

st.sidebar.markdown("[GitHub repository](https://github.com/hamedhoney/alignlab)")

st.sidebar.markdown("[GitHub Actions](https://github.com/hamedhoney/alignlab/actions)")

st.sidebar.caption("Read-only research dashboard · CPU only")

if not RESULTS.is_dir():
    st.warning("The results directory is unavailable.")

try:
    PAGES[page]()
except (OSError, ValueError, KeyError, TypeError) as exc:
    st.error(f"Unable to display this report: {exc}")
    st.caption("Check the artifact schema and repository files.")
