"""Streamlit-only NeuralLab playground.

The UI lives in this file, while the numerical model and deterministic datasets
remain in backend.engine and backend.datasets. Streamlit reruns are used for
controls; training updates placeholders in the same run so the app works on a
single Streamlit process without a separate API service.
"""

from __future__ import annotations

import html
import copy
import time
from typing import Any

import numpy as np
import streamlit as st

from backend.datasets import DATASET_META, make_dataset
from backend.engine import ACTIVATIONS, NeuralNetwork, gradient_check


st.set_page_config(
    page_title="NeuralLab — transparent learning systems",
    page_icon="◇",
    layout="wide",
    initial_sidebar_state="collapsed",
)


DATASET_COPY = {
    "and": ("AND", "Learn a simple logical rule."),
    "or": ("OR", "Learn when either input is active."),
    "xor": ("XOR", "Learn a pattern a straight line cannot solve."),
    "circle": ("Concentric circle", "Separate points by distance from the centre."),
    "spiral": ("Two-arm spiral", "Untangle two winding classes."),
    "linear": ("Linear regression", "Fit a line through noisy observations."),
}


def inject_css(light: bool) -> None:
    """Apply the monochrome design system without introducing app dependencies."""
    palette = (
        {"bg": "#f5f5f5", "panel": "#ffffff", "elevated": "#ffffff", "soft": "#eeeeee", "border": "#dedede", "strong": "#333333", "text": "#171717", "muted": "#6d6d6d"}
        if light
        else {"bg": "#090909", "panel": "#111111", "elevated": "#191919", "soft": "#222222", "border": "#303030", "strong": "#777777", "text": "#f5f5f5", "muted": "#929292"}
    )
    st.markdown(
        f"""
        <style>
        :root {{ color-scheme: {'light' if light else 'dark'}; }}
        .stApp {{ background: {palette['bg']}; color: {palette['text']}; }}
        [data-testid="stHeader"] {{ background: {palette['bg']}; }}
        [data-testid="stSidebar"] {{ background: {palette['panel']}; }}
        .block-container {{ max-width: 1180px; padding-top: 1.25rem; padding-bottom: 3rem; }}
        h1, h2, h3, h4, p, label, [data-testid="stMarkdownContainer"] {{ color: {palette['text']}; }}
        h1 {{ letter-spacing: -.06em; line-height: 1; }}
        h2 {{ letter-spacing: -.04em; }}
        .eyebrow {{ color: {palette['muted']}; font: 10px/1.2 monospace; letter-spacing: .12em; text-transform: uppercase; }}
        .muted {{ color: {palette['muted']}; }}
        .brand {{ display:flex; align-items:center; gap:.6rem; font-weight:700; letter-spacing:-.04em; font-size:1.05rem; margin-bottom:2.2rem; }}
        .brand-mark {{ width:22px; height:22px; display:inline-block; border:1px solid {palette['text']}; transform:rotate(45deg); position:relative; }}
        .brand-mark i {{ width:5px; height:5px; border:1px solid {palette['text']}; border-radius:50%; background:{palette['bg']}; position:absolute; }}
        .brand-mark i:nth-child(1) {{ left:-3px; top:7px; }} .brand-mark i:nth-child(2) {{ right:-3px; top:-3px; }} .brand-mark i:nth-child(3) {{ right:-3px; bottom:-3px; }}
        .hero {{ border-bottom:1px solid {palette['border']}; padding:2.5rem 0 3rem; max-width:760px; }}
        .hero h1 {{ font-size:clamp(2.35rem, 6vw, 4.5rem); margin:.8rem 0 1rem; }}
        .hero p {{ color:{palette['muted']}; font-size:1.05rem; line-height:1.6; max-width:600px; }}
        .section-rule {{ border-top:1px solid {palette['border']}; padding-top:1.6rem; margin-top:2.7rem; }}
        .section-heading {{ display:flex; justify-content:space-between; align-items:end; gap:1rem; margin-bottom:1.1rem; }}
        .section-heading h2 {{ margin:.4rem 0 0; font-size:1.35rem; }}
        .section-meta {{ color:{palette['muted']}; font:10px monospace; }}
        .dataset-card {{ min-height:170px; padding:1rem; border:1px solid {palette['border']}; border-radius:8px; background:{palette['panel']}; }}
        .dataset-card.selected {{ border-color:{palette['text']}; background:{palette['elevated']}; }}
        .dataset-card strong {{ font-size:1rem; }} .dataset-card p {{ color:{palette['muted']}; font-size:.76rem; min-height:2.3rem; }}
        .dataset-card .mini-plot {{ margin-top:.8rem; width:100%; height:55px; }}
        .network-panel {{ border:1px solid {palette['border']}; border-radius:8px; background:{palette['panel']}; padding:.7rem 1rem .8rem; overflow-x:auto; }}
        .training-bar {{ border:1px solid {palette['border']}; border-radius:8px; background:{palette['elevated']}; padding:1rem; margin-top:1rem; }}
        .status {{ display:flex; gap:.6rem; align-items:flex-start; }} .status-dot {{ width:9px; height:9px; border:1px solid {palette['text']}; border-radius:50%; background:{palette['text']}; margin-top:.3rem; }}
        .status strong, .status small {{ display:block; }} .status small {{ color:{palette['muted']}; margin-top:.25rem; font-size:.75rem; }}
        .metric-label {{ color:{palette['muted']}; font:10px monospace; text-transform:uppercase; }} .metric-value {{ font:14px monospace; margin-top:.3rem; }}
        .inspector {{ border:1px solid {palette['strong']}; border-radius:8px; padding:1rem; background:{palette['elevated']}; margin:1rem 0 0 auto; max-width:700px; }}
        .readout {{ border:1px solid {palette['border']}; border-radius:5px; padding:.75rem; }} .readout span {{ color:{palette['muted']}; display:block; font:10px monospace; text-transform:uppercase; }} .readout b {{ display:block; margin-top:.45rem; font:13px monospace; word-break:break-word; }}
        .note {{ color:{palette['muted']}; font-size:.78rem; line-height:1.5; }}
        div[data-testid="stVerticalBlockBorderWrapper"] {{ border-color:{palette['border']} !important; border-radius:8px; }}
        .footer {{ border-top:1px solid {palette['border']}; color:{palette['muted']}; padding-top:1.2rem; margin-top:2.5rem; font-size:.75rem; }}
        button[kind="primary"] {{ background:{palette['text']} !important; color:{palette['bg']} !important; border-color:{palette['text']} !important; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def default_config() -> dict[str, Any]:
    return {
        "dataset": "xor",
        "hidden_layers": [{"neurons": 4, "activation": "tanh"}],
        "learning_rate": 0.8,
        "epochs": 1200,
        "batch_size": 4,
        "seed": 7,
    }


def config_signature(config: dict[str, Any]) -> tuple[Any, ...]:
    return (
        config["dataset"],
        tuple((layer["neurons"], layer["activation"]) for layer in config["hidden_layers"]),
        config["learning_rate"],
        config["epochs"],
        config["batch_size"],
        config["seed"],
    )


def configure_model(config: dict[str, Any]) -> dict[str, Any]:
    X, y, meta = make_dataset(config["dataset"], int(config["seed"]))
    output_activation = "sigmoid" if meta["task"] == "classification" else "linear"
    loss_name = "bce" if meta["task"] == "classification" else "mse"
    sizes = [meta["features"], *[layer["neurons"] for layer in config["hidden_layers"]], meta["outputs"]]
    activations = [layer["activation"] for layer in config["hidden_layers"]] + [output_activation]
    model = NeuralNetwork(sizes, activations, loss_name, seed=int(config["seed"]))
    model.forward(X[:1])
    return {"X": X, "y": y, "meta": meta, "model": model, "selected_index": 0, "history": [], "epoch": 0, "error": None}


def snapshot(state: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    model: NeuralNetwork = state["model"]
    X, y = state["X"], state["y"]
    index = state["selected_index"]
    prediction = model.forward(X[[index]])
    model_snapshot = model.snapshot(0)
    full_prediction = model.forward(X)
    loss = state["history"][-1]["loss"] if state["history"] else model.loss(y, full_prediction)
    return {
        "status": {"epoch": state["epoch"], "total_epochs": int(config["epochs"]), "loss": loss, "progress": state["epoch"] / max(1, int(config["epochs"])), "error": state["error"]},
        "dataset": {**state["meta"], "selected_index": index, "selected_input": X[index].tolist(), "selected_target": y[index].tolist(), "selected_prediction": prediction[0].tolist()},
        "network": model_snapshot,
        "history": state["history"][-600:],
    }


def fmt(value: Any, digits: int = 5) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def dataset_svg(info: dict[str, Any], seed: int) -> str:
    X, y, _ = make_dataset(info["name"], seed)
    width, height = 210, 65
    x_min, x_max = float(np.min(X[:, 0])), float(np.max(X[:, 0]))
    plot_values = X[:, -1] if X.shape[1] > 1 else y[:, 0]
    y_min, y_max = float(np.min(plot_values)), float(np.max(plot_values))
    circles = []
    for row, target in zip(X[:32], y[:32]):
        x = 8 + (float(row[0]) - x_min) / max(1e-9, x_max - x_min) * (width - 16)
        value = float(row[-1]) if X.shape[1] > 1 else float(target[0])
        y_pos = 8 + (1 - (value - y_min) / max(1e-9, y_max - y_min)) * (height - 16)
        color = "#171717" if float(target[0]) > 0.5 else "#929292"
        circles.append(f'<circle cx="{x:.1f}" cy="{y_pos:.1f}" r="2" fill="{color}"/>')
    return f'<svg class="mini-plot" viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(info["label"])} preview"><path d="M8 57H202" stroke="#777" stroke-width="1"/>{"".join(circles)}</svg>'


def network_svg(model_snapshot: dict[str, Any], selected: tuple[str, int, int] | None = None) -> str:
    sizes = model_snapshot["layer_sizes"]
    activations = model_snapshot["activations"]
    weights = model_snapshot["weights"]
    width, height = 900, 430
    x_positions = np.linspace(90, width - 90, len(sizes))
    positions: list[list[tuple[float, float]]] = []
    for layer_size, x in zip(sizes, x_positions):
        ys = np.linspace(72, height - 82, layer_size) if layer_size > 1 else np.array([(height - 72) / 2])
        positions.append([(float(x), float(y)) for y in ys])
    edges: list[str] = []
    max_weight = max((abs(float(value)) for matrix in weights for row in matrix for value in row), default=1.0)
    for layer, matrix in enumerate(weights):
        for dest, row in enumerate(matrix):
            for source, value in enumerate(row):
                x1, y1 = positions[layer][source]
                x2, y2 = positions[layer + 1][dest]
                magnitude = abs(float(value)) / max_weight
                positive = float(value) >= 0
                is_selected = selected == ("weight", layer, source, dest)
                stroke = "#171717" if positive else "#929292"
                dash = "" if positive else ' stroke-dasharray="5 5"'
                selected_attrs = ' stroke="#000" stroke-width="4" opacity="1"' if is_selected else ""
                edges.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{0.7 + magnitude * 3:.2f}" opacity="{0.25 + magnitude * 0.6:.2f}"{dash}{selected_attrs}/><title>Weight {layer + 1}: {source + 1} → {dest + 1}: {float(value):.5f}</title>')
    nodes: list[str] = []
    for layer, layer_nodes in enumerate(positions):
        values = activations[layer]
        max_activation = max((abs(float(value)) for value in values), default=1.0)
        for index, (x, y) in enumerate(layer_nodes):
            intensity = abs(float(values[index])) / max(1e-9, max_activation)
            fill = "#ffffff" if intensity > 0.55 else "#bcbcbc"
            is_selected = selected == ("node", layer, index)
            node_stroke = "3" if is_selected else "1.5"
            nodes.append(f'<g><circle cx="{x:.1f}" cy="{y:.1f}" r="17" fill="{fill}" stroke="#171717" stroke-width="{node_stroke}"/><text x="{x:.1f}" y="{y + 3:.1f}" text-anchor="middle" fill="#171717" font-family="monospace" font-size="9">{float(values[index]):.2f}</text><title>Neuron {layer + 1}, {index + 1}</title></g>')
        label = "INPUT" if layer == 0 else "OUTPUT" if layer == len(sizes) - 1 else f"HIDDEN {layer}"
        nodes.append(f'<text x="{x_positions[layer]:.1f}" y="{height - 25}" text-anchor="middle" fill="#777777" font-family="monospace" font-size="10" letter-spacing="1">{label}</text>')
    return f'<svg viewBox="0 0 {width} {height}" width="100%" style="min-width:650px;display:block" role="img" aria-label="Neural network visualization">{"".join(edges)}{"".join(nodes)}</svg>'


def show_inspector(state: dict[str, Any], snap: dict[str, Any], config: dict[str, Any]) -> None:
    model = snap["network"]
    sizes = model["layer_sizes"]
    st.markdown('<div class="eyebrow">Inspect the model</div>', unsafe_allow_html=True)
    kind = st.radio("Inspect", ["Select an element", "Neuron", "Connection"], horizontal=True, label_visibility="collapsed")
    if kind == "Select an element":
        st.session_state.selected_visual = None
        st.info("Choose Neuron or Connection to inspect live values from the NumPy engine.")
        return
    if kind == "Neuron":
        layer = st.selectbox("Layer", range(len(sizes)), format_func=lambda value: "Input" if value == 0 else "Output" if value == len(sizes) - 1 else f"Hidden {value}")
        index = st.selectbox("Neuron", range(sizes[layer]), format_func=lambda value: f"Neuron {value + 1}")
        selected = ("node", layer, index)
        st.markdown(f'<div class="inspector"><h3>{"Input" if layer == 0 else "Output" if layer == len(sizes)-1 else f"Hidden {layer}"} · Neuron {index + 1}</h3><div class="readout"><span>Activation</span><b>{fmt(model["activations"][layer][index])}</b></div><p class="note">This value is emitted by the live NumPy forward pass. The displayed network highlights this neuron.</p></div>', unsafe_allow_html=True)
    else:
        layers = list(range(len(sizes) - 1))
        layer = st.selectbox("Connection layer", layers, format_func=lambda value: f"Layer {value + 1} → {value + 2}")
        source = st.selectbox("Source neuron", range(sizes[layer]), format_func=lambda value: f"Neuron {value + 1}")
        destination = st.selectbox("Destination neuron", range(sizes[layer + 1]), format_func=lambda value: f"Neuron {value + 1}")
        selected = ("weight", layer, source, destination)
        weight = model["weights"][layer][destination][source]
        update = model["updates"][layer]
        before = update["before"][destination][source]
        gradient = update["gradient"][destination][source]
        after = update["after"][destination][source]
        st.markdown(f'<div class="inspector"><h3>Layer {layer + 1} · Neuron {source + 1} → Neuron {destination + 1}</h3><div class="readout"><span>Current weight</span><b>{fmt(weight, 7)}</b></div></div>', unsafe_allow_html=True)
        cols = st.columns(4)
        for col, label, value in zip(cols, ["Before update", "Gradient", "After update", "Learning rate"], [before, gradient, after, config["learning_rate"]]):
            col.metric(label, fmt(value, 7))
    if st.session_state.selected_visual != selected:
        st.session_state.selected_visual = selected
        st.rerun()


def train(state: dict[str, Any], config: dict[str, Any], progress_bar: Any, status_box: Any, chart_box: Any) -> None:
    model: NeuralNetwork = state["model"]
    rng = np.random.default_rng(int(config["seed"]))
    X, y = state["X"], state["y"]
    epochs = int(config["epochs"])
    batch_size = min(int(config["batch_size"]), len(X))
    update_every = max(1, epochs // 60)
    for epoch in range(1, epochs + 1):
        indices = rng.permutation(len(X))
        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]
            model.train_batch(X[batch], y[batch], float(config["learning_rate"]))
        predictions = model.forward(X)
        state["history"].append({"epoch": float(epoch), "loss": model.loss(y, predictions)})
        state["epoch"] = epoch
        model.forward(X[[state["selected_index"]]])
        if epoch == 1 or epoch == epochs or epoch % update_every == 0:
            progress_bar.progress(epoch / epochs, text=f"Epoch {epoch:,} of {epochs:,}")
            status_box.markdown(f'**Training**  ·  epoch `{epoch:,}/{epochs:,}`  ·  loss `{state["history"][-1]["loss"]:.6f}`')
            chart_box.line_chart({"loss": [point["loss"] for point in state["history"]]}, height=220)
            time.sleep(0.004)
    progress_bar.progress(1.0, text=f"Completed {epochs:,} epochs")
    status_box.success(f"Completed · final loss {state['history'][-1]['loss']:.6f}")


def main() -> None:
    if "applied_config" not in st.session_state:
        st.session_state.applied_config = default_config()
        st.session_state.draft_config = copy.deepcopy(st.session_state.applied_config)
        st.session_state.model_state = configure_model(st.session_state.applied_config)
        st.session_state.model_signature = config_signature(st.session_state.applied_config)
        st.session_state.selected_visual = None
        st.session_state.light = False
    inject_css(st.session_state.light)

    st.markdown('<div class="brand"><span class="brand-mark"><i></i><i></i><i></i></span>Neural<span class="muted">Lab</span></div>', unsafe_allow_html=True)
    nav_cols = st.columns([8, 1, 1])
    with nav_cols[1]:
        st.caption("Playground")
    with nav_cols[2]:
        if st.button("Light" if not st.session_state.light else "Dark", use_container_width=True):
            st.session_state.light = not st.session_state.light
            st.rerun()

    st.markdown('<section class="hero"><div class="eyebrow">Interactive neural network playground</div><h1>Understand how neural networks learn.</h1><p>Build a neural network, train it on real data, and watch how its connections and predictions change.</p></section>', unsafe_allow_html=True)

    applied_config = st.session_state.applied_config
    draft_config = st.session_state.draft_config
    st.markdown('<div class="section-rule"><div class="section-heading"><div><div class="eyebrow">01 / Choose a problem</div><h2>Start with a question.</h2></div></div></div>', unsafe_allow_html=True)
    dataset_names = list(DATASET_META)
    dataset_index = dataset_names.index(applied_config["dataset"])
    selected_dataset = st.radio("Dataset", dataset_names, index=dataset_index, format_func=lambda name: DATASET_COPY[name][0], horizontal=True, label_visibility="collapsed")
    if selected_dataset != applied_config["dataset"]:
        applied_config["dataset"] = selected_dataset
        draft_config = copy.deepcopy(applied_config)
        st.session_state.draft_config = draft_config
        st.session_state.model_state = configure_model(applied_config)
        st.session_state.model_signature = config_signature(applied_config)
        st.session_state.selected_visual = None
        st.rerun()
    card_cols = st.columns(3)
    for index, name in enumerate(dataset_names):
        info = st.session_state.model_state["meta"] if name == applied_config["dataset"] else make_dataset(name, int(applied_config["seed"]))[2]
        with card_cols[index % 3]:
            selected_class = " selected" if name == applied_config["dataset"] else ""
            st.markdown(f'<div class="dataset-card{selected_class}"><strong>{DATASET_COPY[name][0]}</strong><p>{DATASET_COPY[name][1]}</p>{dataset_svg(info, int(applied_config["seed"]))}</div>', unsafe_allow_html=True)

    with st.expander("Advanced configuration", expanded=False):
        st.markdown('<div class="eyebrow">Optional · configure the real model</div>', unsafe_allow_html=True)
        hidden_count = st.number_input("Hidden layers", min_value=0, max_value=5, value=len(draft_config["hidden_layers"]), step=1)
        if hidden_count != len(draft_config["hidden_layers"]):
            current = draft_config["hidden_layers"]
            if hidden_count > len(current):
                current = current + [{"neurons": 4, "activation": "tanh"} for _ in range(int(hidden_count) - len(current))]
            draft_config["hidden_layers"] = current[: int(hidden_count)]
        for index, layer in enumerate(draft_config["hidden_layers"]):
            cols = st.columns([1, 1])
            with cols[0]:
                layer["neurons"] = st.number_input(f"Hidden {index + 1} neurons", min_value=1, max_value=12, value=int(layer["neurons"]), key=f"neurons_{index}")
            with cols[1]:
                layer["activation"] = st.selectbox(f"Hidden {index + 1} activation", sorted(ACTIVATIONS), index=sorted(ACTIVATIONS).index(layer["activation"]), key=f"activation_{index}")
        cols = st.columns(4)
        draft_config["learning_rate"] = cols[0].number_input("Learning rate", min_value=0.001, max_value=10.0, value=float(draft_config["learning_rate"]), step=0.05)
        draft_config["epochs"] = cols[1].number_input("Epochs", min_value=1, max_value=10000, value=int(draft_config["epochs"]), step=100)
        draft_config["batch_size"] = cols[2].number_input("Batch size", min_value=1, max_value=256, value=int(draft_config["batch_size"]), step=1)
        draft_config["seed"] = cols[3].number_input("Random seed", min_value=0, max_value=2_147_483_647, value=int(draft_config["seed"]), step=1)
        if config_signature(draft_config) != st.session_state.model_signature:
            st.warning("These settings are drafts. Apply configuration before training.")
            if st.button("Apply configuration", type="primary"):
                st.session_state.applied_config = copy.deepcopy(draft_config)
                st.session_state.model_state = configure_model(st.session_state.applied_config)
                st.session_state.model_signature = config_signature(st.session_state.applied_config)
                st.session_state.selected_visual = None
                st.rerun()
        st.markdown("**Gradient check**  ·  numerical verification of backpropagation")
        if st.button("Run gradient check"):
            diagnostic = gradient_check()
            if diagnostic["passed"]:
                st.success(f"Passed · {diagnostic['relative_error']:.2e} relative error")
            else:
                st.error(f"Review · {diagnostic['relative_error']:.2e} relative error")

    state = st.session_state.model_state
    applied_config = st.session_state.applied_config
    draft_is_applied = config_signature(st.session_state.draft_config) == st.session_state.model_signature
    snap = snapshot(state, applied_config)
    st.markdown('<div class="section-rule"><div class="section-heading"><div><div class="eyebrow">02 / Explore the model</div><h2>Your neural network</h2></div><span class="section-meta">Select a neuron or connection below</span></div></div>', unsafe_allow_html=True)
    st.markdown('<div class="network-panel">' + network_svg(snap["network"], st.session_state.selected_visual) + '<div class="note">Solid lines are positive weights. Dashed lines are negative. Line thickness reflects magnitude.</div></div>', unsafe_allow_html=True)

    with st.container(border=True):
        left, mid, right = st.columns([1.2, 1, 1.4])
        with left:
            status = "Completed" if snap["status"]["epoch"] >= snap["status"]["total_epochs"] and snap["status"]["epoch"] > 0 else "Ready"
            st.markdown(f'<div class="status"><span class="status-dot"></span><div><div class="eyebrow">Training status</div><strong>{status}</strong><small>{"Start with the default XOR experiment." if status == "Ready" else "The latest run is complete."}</small></div></div>', unsafe_allow_html=True)
        with mid:
            st.metric("Epoch", f'{snap["status"]["epoch"]:,} / {snap["status"]["total_epochs"]:,}')
            st.metric("Loss", fmt(snap["status"]["loss"], 6))
        with right:
            st.progress(float(min(1.0, snap["status"]["progress"])), text=f'{snap["status"]["progress"] * 100:.0f}% progress')
            train_col, reset_col = st.columns(2)
            train_clicked = train_col.button("Train network", type="primary", use_container_width=True, disabled=not draft_is_applied)
            reset_clicked = reset_col.button("Reset", use_container_width=True)
    if reset_clicked:
        st.session_state.model_state = configure_model(applied_config)
        st.session_state.selected_visual = None
        st.rerun()
    if train_clicked:
        progress = st.progress(0.0, text="Preparing training")
        status_box = st.empty()
        chart_box = st.empty()
        train(state, applied_config, progress, status_box, chart_box)
        st.session_state.model_state = state
        st.rerun()

    with st.container(border=True):
        show_inspector(state, snap, applied_config)
    st.markdown('<div class="section-rule"><div class="section-heading"><div><div class="eyebrow">Training history</div><h2>Loss over time</h2></div><span class="section-meta">Actual NumPy history</span></div></div>', unsafe_allow_html=True)
    if snap["history"]:
        st.line_chart({"loss": [point["loss"] for point in snap["history"]]}, height=250)
    else:
        st.info("Train the network to see its loss curve.")

    st.markdown('<div class="footer">NeuralLab · Real values. Real training. No black box.</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
