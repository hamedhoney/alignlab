import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from alignlab.experiment_tracker import (  # noqa: E402
    comparison_rows,
    discover_experiments,
    filter_experiments,
    load_indexed_report,
    summarize_experiments,
)

st.set_page_config(
    page_title="AlignLab Experiment Tracker",
    page_icon="📊",
    layout="wide",
)


@st.cache_data(ttl=300, show_spinner=False)
def load_index():
    """Cache the read-only artifact index."""
    return discover_experiments()


def display_label(record):
    """Generate a unique readable artifact label."""
    return f"{record['run_id']} | {record['category']} | {record['path']}"


def table_rows(records):
    """Create compact experiment table rows."""
    return [
        {
            "Run ID": record["run_id"],
            "Category": record["category"],
            "Status": record["status"],
            "Parent": record["parent"],
            "Profile": record["profile"],
            "Trial": record["trial"],
            "Integrity": record["integrity"],
            "Artifact": record["path"],
        }
        for record in records
    ]


def render_summary(records):
    """Display experiment index metrics."""
    summary = summarize_experiments(records)

    columns = st.columns(4)

    columns[0].metric(
        "Experiment artifacts",
        summary["artifacts"],
    )

    columns[1].metric(
        "Distinct run IDs",
        summary["distinct_run_ids"],
    )

    columns[2].metric(
        "Categories",
        len(summary["categories"]),
    )

    columns[3].metric(
        "Inventory verified",
        summary["integrity"].get("verified", 0),
    )

    left, right = st.columns(2)

    with left:
        frame = pd.DataFrame(
            [
                {
                    "Category": name,
                    "Artifacts": count,
                }
                for name, count in summary["categories"].items()
            ]
        )

        figure = px.bar(
            frame,
            x="Artifacts",
            y="Category",
            orientation="h",
            color="Category",
        )

        figure.update_layout(
            showlegend=False,
            height=400,
        )

        st.plotly_chart(
            figure,
            use_container_width=True,
        )

    with right:
        frame = pd.DataFrame(
            [
                {
                    "Status": name,
                    "Artifacts": count,
                }
                for name, count in summary["statuses"].items()
            ]
        )

        figure = px.pie(
            frame,
            names="Status",
            values="Artifacts",
            hole=0.55,
        )

        figure.update_layout(height=400)

        st.plotly_chart(
            figure,
            use_container_width=True,
        )


def render_inspector(records):
    """Inspect a selected experiment artifact."""
    st.subheader("Experiment inspector")

    lookup = {record["artifact_id"]: record for record in records}

    selected = st.selectbox(
        "Select artifact",
        list(lookup),
        format_func=lambda key: display_label(lookup[key]),
    )

    record = lookup[selected]

    columns = st.columns(3)

    columns[0].metric(
        "Category",
        record["category"],
    )

    columns[1].metric(
        "Status",
        record["status"],
    )

    columns[2].metric(
        "Artifact integrity",
        record["integrity"],
    )

    if record["integrity"] == "failed":
        st.error("Artifact inventory verification failed.")

    elif record["integrity"] != "verified":
        st.warning("This artifact is not verified by a matching local inventory.")

    st.caption("Artifact path")
    st.code(record["path"], language=None)

    st.caption("SHA-256 fingerprint")
    st.code(record["sha256"], language=None)

    if record["metrics"]:
        st.subheader("Recorded metrics")

        metrics = [
            {
                "Metric": name,
                "Value": value,
            }
            for name, value in record["metrics"].items()
        ]

        st.dataframe(
            pd.DataFrame(metrics),
            hide_index=True,
            use_container_width=True,
        )

    with st.expander("Indexed experiment metadata"):
        st.json(record)

    try:
        payload = load_indexed_report(record)

    except (OSError, ValueError) as exc:
        st.error(str(exc))
        return

    with st.expander("Original experiment report"):
        st.json(payload)

    st.download_button(
        "Download experiment report",
        json.dumps(payload, indent=2),
        file_name=Path(record["path"]).name,
        mime="application/json",
    )


def render_comparison(records):
    """Compare selected artifacts side by side."""
    st.subheader("Experiment comparison")

    lookup = {record["artifact_id"]: record for record in records}

    selected = st.multiselect(
        "Select up to four experiment artifacts",
        list(lookup),
        format_func=lambda key: display_label(lookup[key]),
        max_selections=4,
    )

    if len(selected) < 2:
        st.info("Select at least two artifacts to compare.")
        return

    chosen = [lookup[key] for key in selected]

    if len({record["category"] for record in chosen}) > 1:
        st.warning("These artifacts represent different experiment categories.")

    fingerprints = {record["selection_fingerprint"] for record in chosen}

    if None in fingerprints or len(fingerprints) != 1:
        st.warning("A common verified dataset selection has not been established.")

    st.caption(
        "This comparison is descriptive. Matching "
        "metric names do not establish comparable "
        "experimental conditions."
    )

    frame = pd.DataFrame(comparison_rows(chosen))

    frame = frame.rename(
        columns={
            record["artifact_id"]: (f"{index}. {record['run_id']}")
            for index, record in enumerate(chosen, start=1)
        }
    )

    st.dataframe(
        frame,
        hide_index=True,
        use_container_width=True,
    )

    st.download_button(
        "Download comparison CSV",
        frame.to_csv(index=False),
        file_name="experiment_comparison.csv",
        mime="text/csv",
    )


def main():
    """Render the experiment tracking page."""
    st.title("Experiment Tracker")

    st.caption("Search, inspect, and compare recorded AlignLab experiment artifacts.")

    if st.button("Refresh experiment index"):
        load_index.clear()

    with st.spinner("Indexing experiment artifacts..."):
        index = load_index()

    records = index["records"]

    if index["errors"]:
        st.warning(f"{len(index['errors'])} artifacts could not be indexed.")

        with st.expander("Indexing errors"):
            st.dataframe(
                pd.DataFrame(index["errors"]),
                hide_index=True,
                use_container_width=True,
            )

    if not records:
        st.info("No supported experiment artifacts found.")
        return

    render_summary(records)

    st.divider()

    st.subheader("Experiment search")

    query = st.text_input(
        "Search experiments",
        placeholder="sft-pilot, baseline, evaluation...",
    )

    categories = sorted({record["category"] for record in records})

    statuses = sorted({record["status"] for record in records})

    parents = sorted({record["parent"] for record in records if record["parent"] is not None})

    integrity_options = sorted({record["integrity"] for record in records})

    filters = st.columns(4)

    selected_categories = filters[0].multiselect(
        "Category",
        categories,
        default=categories,
    )

    selected_statuses = filters[1].multiselect(
        "Status",
        statuses,
        default=statuses,
    )

    selected_parents = filters[2].multiselect(
        "Parent",
        parents,
    )

    selected_integrity = filters[3].multiselect(
        "Integrity",
        integrity_options,
        default=integrity_options,
    )

    filtered = filter_experiments(
        records,
        query=query,
        categories=selected_categories,
        statuses=selected_statuses,
        parents=selected_parents or None,
        integrity=selected_integrity,
    )

    st.caption(f"Showing {len(filtered)} of {len(records)} artifacts")

    if not filtered:
        st.info("No experiments match the selected filters.")
        return

    frame = pd.DataFrame(table_rows(filtered))

    st.dataframe(
        frame,
        hide_index=True,
        use_container_width=True,
    )

    st.download_button(
        "Export experiment index",
        frame.to_csv(index=False),
        file_name="alignlab_experiments.csv",
        mime="text/csv",
    )

    inspector, comparison = st.tabs(["Artifact Inspector", "Compare Experiments"])

    with inspector:
        render_inspector(filtered)

    with comparison:
        render_comparison(filtered)

    st.divider()

    st.caption(
        "Read-only artifact tracking. "
        "Multiple artifacts may belong to the same run. "
        "Recorded status is not a live Kaggle status."
    )


if __name__ == "__main__":
    main()
