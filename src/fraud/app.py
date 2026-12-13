
import gradio as gr
import pandas as pd
import plotly.express as px
from analytics import load_tables

tables = load_tables()

# Identify experimental sections
model_tables = {
    k: v for k, v in tables.items()
    if "model" in v.columns and "f1" in v.columns
}

shap_tables = {
    k: v for k, v in tables.items()
    if "mean_abs_shap" in v.columns
}

graph_tables = {
    k: v for k, v in tables.items()
    if "variant" in v.columns
}

bloom_tables = {
    k: v for k, v in tables.items()
    if "metric" in v.columns
    and "none" in v.columns
}

# Model performance comparison
def compare_models(section, metric):
    df = model_tables[section].copy()

    if metric not in df.columns:
        return px.bar(title="Metric unavailable"), df

    df[metric] = pd.to_numeric(df[metric], errors="coerce")

    if "protocol" in df.columns:
        df["model"] = df["model"] + " | " + df["protocol"]

    df = df.sort_values(metric, ascending=False)

    fig = px.bar(
        df,
        x="model",
        y=metric,
        color=metric,
        text_auto=".3f",
        title=f"Model comparison — {metric.upper()}",
        color_continuous_scale="Blues"
    )

    return fig, df


# SHAP feature importance
def explain_features(section):
    df = shap_tables[section].copy()
    df = df.sort_values("mean_abs_shap")

    return px.bar(
        df,
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        color="mean_abs_shap",
        title="SHAP Feature Importance",
        color_continuous_scale="Teal"
    )


# Graph feature evaluation
def compare_graph(section):
    df = graph_tables[section].copy()

    metrics = [
        m for m in ["f1", "roc_auc", "precision", "recall", "cpi"]
        if m in df.columns
    ]

    return px.bar(
        df,
        x="variant",
        y=metrics,
        barmode="group",
        title="Graph Feature Ablation Analysis"
    )


# Bloom filter performance
def analyze_bloom(section, metric):
    df = bloom_tables[section].set_index("metric").T
    df.index.name = "configuration"
    df = df.reset_index()

    if metric not in df.columns:
        return px.bar(title="Metric unavailable"), df

    df[metric] = pd.to_numeric(df[metric], errors="coerce")

    fig = px.bar(
        df,
        x="configuration",
        y=metric,
        color="configuration",
        text_auto=".3f",
        title=f"Bloom Filter — {metric}"
    )

    return fig, df


# Dashboard interface
with gr.Blocks(title="BloomGate Analytics") as demo:

    gr.Markdown("""
    # BloomGate | Fraud Detection Analytics
    Interactive analysis of healthcare fraud detection
    experiments using machine learning, graph features
    and Counting Bloom Filters.

    **Data source:** Existing project experimental results.
    """)

    with gr.Tab("Model Comparison"):

        model_section = gr.Dropdown(
            choices=list(model_tables),
            value=next(iter(model_tables)),
            label="Experiment"
        )

        model_metric = gr.Dropdown(
            choices=[
                "f1", "roc_auc", "precision",
                "recall", "accuracy", "cpi"
            ],
            value="f1",
            label="Evaluation metric"
        )

        model_button = gr.Button("Compare Models")
        model_plot = gr.Plot()
        model_data = gr.Dataframe()

        model_button.click(
            compare_models,
            inputs=[model_section, model_metric],
            outputs=[model_plot, model_data]
        )

    with gr.Tab("Explainable AI"):

        shap_section = gr.Dropdown(
            choices=list(shap_tables),
            value=next(iter(shap_tables)),
            label="SHAP experiment"
        )

        shap_button = gr.Button("Analyze Features")
        shap_plot = gr.Plot()

        shap_button.click(
            explain_features,
            inputs=shap_section,
            outputs=shap_plot
        )

    with gr.Tab("Graph Analysis"):

        graph_section = gr.Dropdown(
            choices=list(graph_tables),
            value=next(iter(graph_tables)),
            label="Graph experiment"
        )

        graph_button = gr.Button("Compare Features")
        graph_plot = gr.Plot()

        graph_button.click(
            compare_graph,
            inputs=graph_section,
            outputs=graph_plot
        )

    with gr.Tab("Bloom Filter"):

        bloom_section = gr.Dropdown(
            choices=list(bloom_tables),
            value=next(iter(bloom_tables)),
            label="Streaming experiment"
        )

        bloom_metric = gr.Dropdown(
            choices=[
                "filtered_off_pct",
                "passed_to_model_pct",
                "system_f1",
                "system_recall",
                "system_precision",
                "wall_secs",
                "model_stage_secs"
            ],
            value="filtered_off_pct",
            label="Performance metric"
        )

        bloom_button = gr.Button("Analyze Performance")
        bloom_plot = gr.Plot()
        bloom_data = gr.Dataframe()

        bloom_button.click(
            analyze_bloom,
            inputs=[bloom_section, bloom_metric],
            outputs=[bloom_plot, bloom_data]
        )

if __name__ == "__main__":
    demo.launch(share=True)
