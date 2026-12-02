import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from alignlab.dashboard import load_registry  # noqa: E402
from alignlab.lineage import (  # noqa: E402
    STATUS_COLORS,
    ancestors,
    build_graph,
    filter_models,
    inspect_model,
    summarize_registry,
)

st.set_page_config(
    page_title="AlignLab Model Lineage",
    page_icon="🧬",
    layout="wide",
)


def render_graph(graph, selected, lineage):
    """Render the interactive model ancestry graph."""
    figure = go.Figure()

    positions = {node["id"]: (node["x"], node["y"]) for node in graph["nodes"]}

    for edge in graph["edges"]:
        source = edge["source"]
        target = edge["target"]

        x0, y0 = positions[source]
        x1, y1 = positions[target]

        highlighted = source in lineage and target in lineage

        figure.add_annotation(
            x=x1,
            y=y1 + 0.12,
            ax=x0,
            ay=y0 - 0.12,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1,
            arrowwidth=2.5 if highlighted else 1,
            arrowcolor=("#38BDF8" if highlighted else "#64748B"),
            text="",
        )

    for node in graph["nodes"]:
        model_id = node["id"]
        is_selected = model_id == selected

        figure.add_trace(
            go.Scatter(
                x=[node["x"]],
                y=[node["y"]],
                mode="markers+text",
                text=[model_id],
                textposition="bottom center",
                customdata=[model_id],
                name=model_id,
                marker={
                    "size": 42 if is_selected else 32,
                    "color": node["color"],
                    "line": {
                        "width": 4 if is_selected else 1,
                        "color": "#E2E8F0",
                    },
                },
                hovertext=[
                    f"Model: {model_id}<br>"
                    f"Method: {node['method']}<br>"
                    f"Status: {node['status']}<br>"
                    f"Depth: {node['depth']}"
                ],
                hoverinfo="text",
                showlegend=False,
            )
        )

    figure.update_layout(
        height=max(
            420,
            180 * (graph["maximum_depth"] + 1),
        ),
        margin={
            "l": 30,
            "r": 30,
            "t": 30,
            "b": 50,
        },
        xaxis={
            "visible": False,
            "fixedrange": False,
        },
        yaxis={
            "visible": False,
            "fixedrange": False,
            "range": [
                -graph["maximum_depth"] - 0.5,
                0.5,
            ],
        },
        hovermode="closest",
        dragmode="pan",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    return figure


def display_fingerprint(label, value):
    """Display an optional provenance fingerprint."""
    st.caption(label)

    if value:
        st.code(value, language=None)
    else:
        st.write("Not recorded")


def main():
    """Render the lineage explorer."""
    st.title("Model Lineage Explorer")

    st.caption(
        "Explore model ancestry, training stages, artifact provenance, and verification status."
    )

    try:
        models = load_registry()
        summary = summarize_registry(models)

    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Unable to load model lineage: {exc}")
        return

    columns = st.columns(4)

    columns[0].metric(
        "Registered models",
        summary["total_models"],
    )

    columns[1].metric(
        "Verified models",
        summary["statuses"].get("verified", 0),
    )

    columns[2].metric(
        "Root models",
        len(summary["roots"]),
    )

    columns[3].metric(
        "Maximum lineage depth",
        summary["maximum_depth"],
    )

    st.success("Registry ancestry validation passed.")

    st.divider()

    methods = sorted(summary["methods"])
    statuses = sorted(summary["statuses"])

    filters = st.columns(2)

    selected_methods = filters[0].multiselect(
        "Training methods",
        methods,
        default=methods,
    )

    selected_statuses = filters[1].multiselect(
        "Model statuses",
        statuses,
        default=statuses,
    )

    visible = filter_models(
        models,
        methods=selected_methods,
        statuses=selected_statuses,
    )

    if not visible:
        st.info("No models match the selected filters.")
        return

    st.caption("Ancestors are retained automatically when filtering descendant models.")

    if st.session_state.get("lineage_selected") not in visible:
        st.session_state["lineage_selected"] = sorted(visible)[0]

    selected = st.selectbox(
        "Inspect model",
        sorted(visible),
        key="lineage_selected",
    )

    graph = build_graph(visible)
    lineage = ancestors(models, selected)

    figure = render_graph(
        graph,
        selected,
        lineage,
    )

    event = st.plotly_chart(
        figure,
        use_container_width=True,
        key="lineage_graph",
        on_select="rerun",
        selection_mode="points",
    )

    points = event.selection.points

    if points:
        clicked = points[0].get("customdata")

        if isinstance(clicked, list):
            clicked = clicked[0] if clicked else None

        if clicked in visible:
            st.caption(f"Graph selection: {clicked}")

            if clicked != selected:
                st.info("Select this model in the inspector above to view its provenance.")

    legend = [
        {
            "Status": status,
            "Models": count,
            "Color": STATUS_COLORS.get(
                status,
                "#64748B",
            ),
        }
        for status, count in summary["statuses"].items()
    ]

    with st.expander("Status legend"):
        st.dataframe(
            pd.DataFrame(legend),
            hide_index=True,
            use_container_width=True,
        )

    st.divider()

    details = inspect_model(models, selected)

    st.subheader(selected)

    columns = st.columns(4)

    columns[0].metric(
        "Method",
        details["method"].upper(),
    )

    columns[1].metric(
        "Status",
        details["status"] or "Unknown",
    )

    columns[2].metric(
        "Training examples",
        details["training_examples"] if details["training_examples"] is not None else "N/A",
    )

    columns[3].metric(
        "Descendants",
        len(details["descendants"]),
    )

    st.subheader("Model ancestry")

    st.code(
        " → ".join(lineage),
        language=None,
    )

    relations = st.columns(2)

    with relations[0]:
        st.markdown("**Direct children**")

        if details["children"]:
            for child in details["children"]:
                st.write(child)
        else:
            st.caption("No registered children.")

    with relations[1]:
        st.markdown("**All descendants**")

        if details["descendants"]:
            for descendant in details["descendants"]:
                st.write(descendant)
        else:
            st.caption("No registered descendants.")

    st.subheader("Artifact provenance")

    display_fingerprint(
        "Immutable repository revision",
        details["revision"],
    )

    display_fingerprint(
        "Adapter fingerprint",
        details["adapter_fingerprint"],
    )

    display_fingerprint(
        "Experiment manifest fingerprint",
        details["manifest_fingerprint"],
    )

    if details["distribution_verified"]:
        st.success("Registry records verified adapter distribution.")
    else:
        st.info("Verified distribution is not recorded for this model.")

    links = st.columns(2)

    if details["repository"]:
        links[0].link_button(
            "Hugging Face artifact",
            "https://huggingface.co/" + details["repository"],
        )

    if details["kaggle_dataset"]:
        links[1].link_button(
            "Kaggle adapter dataset",
            "https://www.kaggle.com/datasets/" + details["kaggle_dataset"],
        )

    with st.expander("Complete model metadata"):
        st.json(details["metadata"])

    st.download_button(
        "Download model provenance",
        json.dumps(details, indent=2),
        file_name=f"{selected}-provenance.json",
        mime="application/json",
    )

    st.caption(
        "Read-only registry visualization. No remote model verification or inference is performed."
    )


if __name__ == "__main__":
    main()
