"""Streamlit-only NeuralLab playground.

The presentation lives here; the numerical model and deterministic datasets
remain in backend.engine and backend.datasets.
"""

from __future__ import annotations

import copy
import math
import time
from string import Template
from typing import Any

import numpy as np
import streamlit as st

from backend.datasets import DATASET_META, make_dataset
from backend.engine import ACTIVATIONS, NeuralNetwork, gradient_check


st.set_page_config(
    page_title="NeuralLab — see a network learn",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)


DATASET_COPY: dict[str, dict[str, str]] = {
    "and": {"title": "AND gate", "blurb": "Two inputs, one rule: both must be on."},
    "or": {"title": "OR gate", "blurb": "Either input being on is enough."},
    "xor": {"title": "XOR gate", "blurb": "The classic case a straight line cannot solve."},
    "circle": {"title": "Concentric circle", "blurb": "Separate points by distance from the centre."},
    "spiral": {"title": "Two-arm spiral", "blurb": "Untangle two interleaving arms."},
    "linear": {"title": "Linear regression", "blurb": "Fit a line through noisy observations."},
}

# Recommended starting architecture per dataset. These are chosen so every
# dataset demonstrates learning out of the box.
PRESETS: dict[str, dict[str, Any]] = {
    "and": {
        "hidden_layers": [{"neurons": 4, "activation": "tanh"}],
        "learning_rate": 0.8,
        "epochs": 1200,
        "batch_size": 4,
    },
    "or": {
        "hidden_layers": [{"neurons": 4, "activation": "tanh"}],
        "learning_rate": 0.8,
        "epochs": 1200,
        "batch_size": 4,
    },
    "xor": {
        "hidden_layers": [{"neurons": 4, "activation": "tanh"}],
        "learning_rate": 0.8,
        "epochs": 1200,
        "batch_size": 4,
    },
    "circle": {
        "hidden_layers": [
            {"neurons": 8, "activation": "tanh"},
            {"neurons": 8, "activation": "tanh"},
        ],
        "learning_rate": 0.3,
        "epochs": 2000,
        "batch_size": 16,
    },
    "spiral": {
        "hidden_layers": [
            {"neurons": 16, "activation": "tanh"},
            {"neurons": 16, "activation": "tanh"},
        ],
        "learning_rate": 0.2,
        "epochs": 3000,
        "batch_size": 16,
    },
    "linear": {
        "hidden_layers": [{"neurons": 4, "activation": "tanh"}],
        "learning_rate": 0.3,
        "epochs": 1200,
        "batch_size": 16,
    },
}


def tokens() -> dict[str, str]:
    return {
        "bg": "#0b0b0c",
        "panel": "rgba(22,22,24,.86)",
        "panel2": "rgba(255,255,255,.05)",
        "border": "rgba(255,255,255,.10)",
        "border_strong": "rgba(255,255,255,.20)",
        "text": "#ededed",
        "muted": "#a3a3a3",
        "faint": "#7a7a7a",
        "accent": "#d9d9d9",
        "accent2": "#8f8f8f",
        "accent_soft": "rgba(255,255,255,.12)",
        "pos": "#ededed",
        "neg": "#9a9a9a",
        "neg_fill": "#3f3f3f",
        "warn": "#c4c4c4",
        "grid": "rgba(255,255,255,.08)",
        "node": "#1c1c1e",
        "node_edge": "rgba(255,255,255,.24)",
        "glow_a": "rgba(255,255,255,.06)",
        "glow_b": "rgba(255,255,255,.04)",
        "shadow": "rgba(0,0,0,.6)",
        "ink": "#0b0b0c",
    }


CSS_TEMPLATE = Template(
    """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root { color-scheme: $scheme; }

html, body, .stApp {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  background: $bg;
  color: $text;
}
.stApp {
  background-image:
    radial-gradient(1000px 520px at 8% -10%, $glow_a, transparent 62%),
    radial-gradient(900px 500px at 96% 2%, $glow_b, transparent 58%);
  background-attachment: fixed;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 1.2rem; }
[data-testid="stDecoration"] { display: none; }
.block-container { max-width: 1300px; padding: 1.1rem 2rem 3.5rem; }

/* ---------- top bar ---------- */
.nl-topbar { display:flex; align-items:center; justify-content:space-between; padding:.35rem 0 .9rem; border-bottom:1px solid $border; }
.nl-brand { display:flex; align-items:center; gap:.7rem; font-weight:800; letter-spacing:-.03em; font-size:1.08rem; color:$text; }
.nl-brand .mark { width:27px; height:27px; position:relative; display:inline-grid; place-items:center; border-radius:9px; background:linear-gradient(135deg, $accent, $accent2); box-shadow:0 6px 18px -8px $accent; }
.nl-brand .mark svg { width:17px; height:17px; }
.nl-brand small { color:$muted; font-weight:500; letter-spacing:.02em; }
.nl-chip { display:inline-flex; align-items:center; gap:.4rem; padding:.32rem .6rem; border:1px solid $border; border-radius:999px; color:$muted; font:500 .72rem 'JetBrains Mono', monospace; white-space:nowrap; }
.nl-chip .dot { width:6px; height:6px; border-radius:50%; background:$pos; box-shadow:0 0 10px $pos; }

/* ---------- hero ---------- */
.nl-hero { padding: 2.4rem 0 1.5rem; }
.nl-eyebrow { display:inline-flex; align-items:center; gap:.5rem; color:$muted; font:500 .72rem 'JetBrains Mono', monospace; letter-spacing:.16em; text-transform:uppercase; }
.nl-eyebrow .dot { width:7px; height:7px; border-radius:50%; background:$accent; box-shadow:0 0 12px $accent; }
.nl-hero h1 { margin:.9rem 0 .8rem; font-size:clamp(2.4rem, 5.6vw, 4.1rem); line-height:1.02; letter-spacing:-.045em; font-weight:800; color:$text; }
.nl-hero h1 .grad { background:linear-gradient(100deg, $accent, $accent2 70%); -webkit-background-clip:text; background-clip:text; color:transparent; }
.nl-hero p { max-width:660px; margin:0; color:$muted; font-size:1.02rem; line-height:1.65; }
.nl-hero-chips { display:flex; flex-wrap:wrap; gap:.5rem; margin-top:1.2rem; }
.nl-hero-chips .nl-chip { color:$text; background:$panel2; }

/* ---------- sections ---------- */
.nl-sec { display:flex; align-items:center; gap:.6rem; margin:.15rem 0 .7rem; }
.nl-sec .num { font:600 .68rem 'JetBrains Mono', monospace; color:$accent; border:1px solid $accent; border-radius:6px; padding:.1rem .36rem; }
.nl-sec .title { font:600 .76rem 'JetBrains Mono', monospace; letter-spacing:.14em; text-transform:uppercase; color:$muted; }
.nl-copy { color:$muted; font-size:.86rem; line-height:1.55; margin:.15rem 0 0; }
.nl-hint { color:$faint; font-size:.72rem; line-height:1.5; margin:.4rem 0 0; }

/* ---------- cards ---------- */
.st-key-card_problem,
.st-key-card_architecture,
.st-key-card_training_config,
.st-key-card_diagnostics,
.st-key-card_dataset,
.st-key-card_network,
.st-key-card_training,
.st-key-card_inspect {
  background:$panel;
  border:1px solid $border;
  border-radius:16px;
  padding:.55rem .35rem .6rem;
  box-shadow:0 30px 70px -55px $shadow, inset 0 1px 0 rgba(255,255,255,.03);
}
.st-key-card_problem > div,
.st-key-card_architecture > div,
.st-key-card_training_config > div,
.st-key-card_diagnostics > div,
.st-key-card_dataset > div,
.st-key-card_network > div,
.st-key-card_training > div,
.st-key-card_inspect > div { padding:.1rem .55rem .2rem; }

/* ---------- widgets ---------- */
[data-testid="stWidgetLabel"] p { color:$muted; font-size:.76rem; font-weight:500; letter-spacing:.01em; }
.stButton > button, [data-testid="stBaseButton-secondary"] {
  border-radius:10px; border:1px solid $border; background:$panel2; color:$text;
  font-weight:600; font-size:.85rem; transition:all .15s ease;
}
.stButton > button:hover, [data-testid="stBaseButton-secondary"]:hover { border-color:$accent; color:$accent; }
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background:linear-gradient(135deg, $accent, $accent2); color:$ink; border:none;
  box-shadow:0 10px 26px -12px $accent;
}
.stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover { filter:brightness(1.06); color:$ink; }
.stButton > button:disabled { opacity:.45; }

[data-testid="stNumberInput"] input, [data-testid="stTextInput"] input {
  background:$panel2; color:$text; border-radius:9px;
}
[data-baseweb="select"] > div { background:$panel2; border-color:$border; border-radius:9px; }
[data-baseweb="popover"] { background:$panel; }

[data-testid="stSegmentedControl"] button {
  border-radius:9px; border:1px solid $border; background:transparent; color:$muted;
  font-weight:600; font-size:.8rem;
}
[data-testid="stSegmentedControl"] button:hover { color:$text; border-color:$border_strong; }
[data-testid="stSegmentedControl"] button[aria-checked="true"],
[data-testid="stSegmentedControl"] button[aria-selected="true"],
[data-testid="stSegmentedControl"] button[data-selected="true"] {
  background:$accent_soft; color:$accent; border-color:$accent;
}

[data-testid="stProgress"] p { color:$muted; font-size:.76rem; }

[data-testid="stSlider"] [role="slider"] { background:$accent !important; }
[data-testid="stSlider"] [data-testid="stTickBar"] { display:none; }

/* ---------- metric strip ---------- */
.nl-metrics { display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:.55rem; margin:.2rem 0 .7rem; }
.nl-metric { border:1px solid $border; border-radius:12px; padding:.6rem .7rem; background:$panel2; }
.nl-metric .k { color:$muted; font:500 .64rem 'JetBrains Mono', monospace; letter-spacing:.12em; text-transform:uppercase; }
.nl-metric .v { color:$text; font:600 1.18rem 'JetBrains Mono', monospace; margin-top:.28rem; letter-spacing:-.02em; }
.nl-metric .h { color:$faint; font-size:.68rem; margin-top:.18rem; }
.nl-metric.accent .v { color:$accent; }
.nl-metric.pos .v { color:$pos; }
.nl-metric.neg .v { color:$neg; }

/* ---------- status ---------- */
.nl-status { display:inline-flex; align-items:center; gap:.45rem; padding:.28rem .62rem; border-radius:999px; font:600 .72rem 'JetBrains Mono', monospace; letter-spacing:.06em; text-transform:uppercase; }
.nl-status.ready { color:$muted; border:1px solid $border; background:$panel2; }
.nl-status.live { color:$accent; border:1px solid $accent; background:$accent_soft; }
.nl-status.live .pulse { width:7px; height:7px; border-radius:50%; background:$accent; animation:nl-pulse 1.1s ease-in-out infinite; }
.nl-status.done { color:$pos; border:1px solid $pos; background:rgba(255,255,255,.08); }
@keyframes nl-pulse { 0%,100%{opacity:.35; transform:scale(.8)} 50%{opacity:1; transform:scale(1.15)} }

/* ---------- panels ---------- */
.nl-panel-head { display:flex; align-items:flex-start; justify-content:space-between; gap:1rem; margin-bottom:.35rem; }
.nl-panel-head h3 { margin:0; font-size:1rem; letter-spacing:-.02em; color:$text; }
.nl-panel-head .sub { color:$muted; font:500 .7rem 'JetBrains Mono', monospace; margin-top:.2rem; }
.nl-legend { display:flex; flex-wrap:wrap; gap:.8rem; margin-top:.5rem; color:$muted; font-size:.72rem; }
.nl-legend span { display:inline-flex; align-items:center; gap:.35rem; }
.nl-legend i { width:16px; height:0; border-top:2px solid; display:inline-block; }
.nl-legend i.dash { border-top-style:dashed; }

/* ---------- dataset meta ---------- */
.nl-tags { display:flex; flex-wrap:wrap; gap:.4rem; margin-top:.45rem; }
.nl-tag { border:1px solid $border; border-radius:999px; padding:.18rem .5rem; color:$muted; font:500 .66rem 'JetBrains Mono', monospace; }
.nl-tag b { color:$text; font-weight:600; }

/* ---------- readouts ---------- */
.nl-readout { border:1px solid $border; border-radius:11px; padding:.6rem .7rem; background:$panel2; margin-top:.45rem; }
.nl-readout .k { color:$muted; font:500 .64rem 'JetBrains Mono', monospace; letter-spacing:.1em; text-transform:uppercase; }
.nl-readout .v { color:$text; font:600 .92rem 'JetBrains Mono', monospace; margin-top:.25rem; word-break:break-word; }
.nl-readout.pos .v { color:$pos; }
.nl-readout.neg .v { color:$neg; }
.nl-bar { height:6px; border-radius:999px; background:$panel2; overflow:hidden; margin-top:.45rem; }
.nl-bar > span { display:block; height:100%; border-radius:999px; background:linear-gradient(90deg,$accent,$accent2); }

.nl-live { display:flex; align-items:center; gap:.5rem; flex-wrap:wrap; margin:.35rem 0 .45rem; }
.nl-live-k { color:$faint; font:500 .66rem 'JetBrains Mono', monospace; letter-spacing:.08em; text-transform:uppercase; margin-left:.35rem; }
.nl-live b { color:$text; font:600 .82rem 'JetBrains Mono', monospace; }
.nl-empty { border:1px dashed $border; border-radius:12px; padding:1.6rem; text-align:center; color:$faint; font-size:.82rem; }
.nl-draft { border:1px solid $warn; color:$warn; background:rgba(255,255,255,.06); border-radius:9px; padding:.4rem .6rem; font-size:.75rem; margin:.45rem 0; }

/* ---------- footer ---------- */
.nl-footer { margin-top:2.4rem; padding-top:1.1rem; border-top:1px solid $border; color:$faint; font-size:.75rem; display:flex; justify-content:space-between; gap:1rem; flex-wrap:wrap; }
.nl-footer b { color:$muted; font-weight:600; }

/* streamlit chrome */
[data-testid="stMetric"] { background:transparent; }
[data-testid="stExpander"] { border:1px solid $border; border-radius:12px; }
hr { border-color:$border; }
"""
)


def inject_css(t: dict[str, str]) -> None:
    css = CSS_TEMPLATE.substitute(scheme="dark", **t)
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# State and model helpers
# ---------------------------------------------------------------------------


def preset_config(name: str, seed: int = 7) -> dict[str, Any]:
    preset = PRESETS[name]
    return {
        "dataset": name,
        "hidden_layers": copy.deepcopy(preset["hidden_layers"]),
        "learning_rate": float(preset["learning_rate"]),
        "epochs": int(preset["epochs"]),
        "batch_size": int(preset["batch_size"]),
        "seed": int(seed),
    }


def default_config() -> dict[str, Any]:
    return preset_config("xor", 7)


def config_signature(config: dict[str, Any]) -> tuple[Any, ...]:
    return (
        config["dataset"],
        tuple((int(layer["neurons"]), layer["activation"]) for layer in config["hidden_layers"]),
        float(config["learning_rate"]),
        int(config["epochs"]),
        int(config["batch_size"]),
        int(config["seed"]),
    )


def configure_model(config: dict[str, Any]) -> dict[str, Any]:
    X, y, meta = make_dataset(config["dataset"], int(config["seed"]))
    output_activation = "sigmoid" if meta["task"] == "classification" else "linear"
    loss_name = "bce" if meta["task"] == "classification" else "mse"
    sizes = [meta["features"], *[int(layer["neurons"]) for layer in config["hidden_layers"]], meta["outputs"]]
    activations = [layer["activation"] for layer in config["hidden_layers"]] + [output_activation]
    model = NeuralNetwork(sizes, activations, loss_name, seed=int(config["seed"]))
    model.forward(X[:1])
    return {
        "X": X,
        "y": y,
        "meta": meta,
        "model": model,
        "selected_index": 0,
        "history": [],
        "epoch": 0,
        "error": None,
    }


def snapshot(state: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    model: NeuralNetwork = state["model"]
    X, y = state["X"], state["y"]
    index = min(max(int(state["selected_index"]), 0), len(X) - 1)
    state["selected_index"] = index

    selected_prediction = model.forward(X[[index]])
    network = model.snapshot(0)
    full_prediction = model.forward(X)
    loss = float(state["history"][-1]["loss"]) if state["history"] else float(model.loss(y, full_prediction))

    task = state["meta"]["task"]
    if task == "classification":
        accuracy = float(np.mean((full_prediction > 0.5) == (y > 0.5)))
        score_label, score_value = "Accuracy", f"{accuracy * 100:.1f}%"
        correct = bool((selected_prediction[0, 0] > 0.5) == (y[index, 0] > 0.5))
    else:
        residual = float(np.sum((y - full_prediction) ** 2))
        total = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - residual / total if total > 0 else 0.0
        score_label, score_value = "R²", f"{r2:.3f}"
        correct = None

    return {
        "status": {
            "epoch": int(state["epoch"]),
            "total_epochs": int(config["epochs"]),
            "loss": loss,
            "progress": min(1.0, state["epoch"] / max(1, int(config["epochs"]))),
            "error": state["error"],
        },
        "dataset": {
            **state["meta"],
            "selected_index": index,
            "selected_input": X[index].tolist(),
            "selected_target": y[index].tolist(),
            "selected_prediction": selected_prediction[0].tolist(),
            "correct": correct,
        },
        "metrics": {"score_label": score_label, "score_value": score_value},
        "network": network,
        "history": state["history"][-800:],
    }


def fmt(value: Any, digits: int = 5) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _mix(c1: str, c2: str, t: float) -> str:
    """Blend two hex colours; used to tint nodes and decision surfaces."""
    t = max(0.0, min(1.0, t))
    a, b = c1.lstrip("#"), c2.lstrip("#")
    if len(a) == 3:
        a = "".join(ch * 2 for ch in a)
    if len(b) == 3:
        b = "".join(ch * 2 for ch in b)
    r1, g1, b1 = int(a[0:2], 16), int(a[2:4], 16), int(a[4:6], 16)
    r2, g2, b2 = int(b[0:2], 16), int(b[2:4], 16), int(b[4:6], 16)
    return f"#{round(r1 + (r2 - r1) * t):02x}{round(g1 + (g2 - g1) * t):02x}{round(b1 + (b2 - b1) * t):02x}"


def _text_on(fill: str, t: dict[str, str]) -> str:
    """Pick a readable text colour for a hex fill."""
    a = fill.lstrip("#")
    if len(a) == 3:
        a = "".join(ch * 2 for ch in a)
    channels = [int(a[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    return t["ink"] if luminance > 0.35 else t["text"]


# ---------------------------------------------------------------------------
# SVG renderers
# ---------------------------------------------------------------------------


def dataset_plot_svg(state: dict[str, Any], t: dict[str, str], width: int = 700, height: int = 330) -> str:
    X, y, meta = state["X"], state["y"], state["meta"]
    model: NeuralNetwork = state["model"]
    pad_l, pad_r, pad_t, pad_b = 48, 14, 14, 32
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b

    cells: list[str] = []
    dots: list[str] = []

    if meta["task"] == "classification":
        x0, x1 = X[:, 0], X[:, 1]
        xmin, xmax = float(x0.min()), float(x0.max())
        ymin, ymax = float(x1.min()), float(x1.max())
        padx = (xmax - xmin) * 0.10 or 0.1
        pady = (ymax - ymin) * 0.10 or 0.1
        xmin, xmax = xmin - padx, xmax + padx
        ymin, ymax = ymin - pady, ymax + pady

        def sx(value: float) -> float:
            return pad_l + (value - xmin) / (xmax - xmin) * pw

        def sy(value: float) -> float:
            return pad_t + (1 - (value - ymin) / (ymax - ymin)) * ph

        gx, gy = 40, 28
        grid_points = np.array(
            [
                (xmin + (i + 0.5) / gx * (xmax - xmin), ymin + (j + 0.5) / gy * (ymax - ymin))
                for j in range(gy)
                for i in range(gx)
            ],
            dtype=float,
        )
        predictions = model.forward(grid_points)
        cw, ch = pw / gx, ph / gy
        for k, prediction in enumerate(predictions):
            probability = float(prediction[0])
            base = _mix(t["neg_fill"], t["pos"], probability)
            fill = _mix(t["bg"], base, 0.58)
            i, j = k % gx, k // gx
            cells.append(
                f'<rect x="{pad_l + i * cw:.1f}" y="{pad_t + j * ch:.1f}" '
                f'width="{cw + 0.5:.1f}" height="{ch + 0.5:.1f}" fill="{fill}"/>'
            )

        for row, target in zip(X, y):
            positive = float(target[0]) > 0.5
            fill = t["text"] if positive else t["bg"]
            stroke = t["bg"] if positive else t["text"]
            dots.append(
                f'<circle cx="{sx(float(row[0])):.1f}" cy="{sy(float(row[1])):.1f}" r="3.4" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>'
            )
        index = min(state["selected_index"], len(X) - 1)
        dots.append(
            f'<circle cx="{sx(float(X[index][0])):.1f}" cy="{sy(float(X[index][1])):.1f}" '
            f'r="8" fill="none" stroke="{t["text"]}" stroke-width="2"/>'
        )
    else:
        xv, yv = X[:, 0], y[:, 0]
        xmin, xmax = float(xv.min()), float(xv.max())
        ymin, ymax = float(yv.min()), float(yv.max())
        padx = (xmax - xmin) * 0.06 or 0.1
        pady = (ymax - ymin) * 0.10 or 0.1
        xmin, xmax = xmin - padx, xmax + padx
        ymin, ymax = ymin - pady, ymax + pady

        def sx(value: float) -> float:
            return pad_l + (value - xmin) / (xmax - xmin) * pw

        def sy(value: float) -> float:
            return pad_t + (1 - (value - ymin) / (ymax - ymin)) * ph

        line_x = np.linspace(xmin, xmax, 160).reshape(-1, 1)
        line_y = model.forward(line_x)[:, 0]
        curve = " ".join(f"{sx(float(a)):.1f},{sy(float(b)):.1f}" for a, b in zip(line_x[:, 0], line_y))
        cells.append(
            f'<polyline points="{curve}" fill="none" stroke="{t["accent"]}" '
            f'stroke-width="2.2" opacity="0.9"/>'
        )
        for a, b in zip(xv, yv):
            dots.append(
                f'<circle cx="{sx(float(a)):.1f}" cy="{sy(float(b)):.1f}" r="3.2" '
                f'fill="{t["text"]}" stroke="{t["bg"]}" stroke-width="1"/>'
            )
        index = min(state["selected_index"], len(X) - 1)
        dots.append(
            f'<circle cx="{sx(float(xv[index])):.1f}" cy="{sy(float(yv[index])):.1f}" '
            f'r="8" fill="none" stroke="{t["text"]}" stroke-width="2"/>'
        )

    grid: list[str] = []
    for k in range(1, 4):
        gy_pos = pad_t + ph * k / 4
        gx_pos = pad_l + pw * k / 4
        grid.append(
            f'<line x1="{pad_l}" y1="{gy_pos:.1f}" x2="{pad_l + pw}" y2="{gy_pos:.1f}" '
            f'stroke="{t["grid"]}" stroke-width="1"/>'
        )
        grid.append(
            f'<line x1="{gx_pos:.1f}" y1="{pad_t}" x2="{gx_pos:.1f}" y2="{pad_t + ph}" '
            f'stroke="{t["grid"]}" stroke-width="1"/>'
        )

    frame = (
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" rx="8" '
        f'fill="none" stroke="{t["border"]}"/>'
    )
    labels = [
        f'<text x="{pad_l}" y="{height - 10}" fill="{t["faint"]}" font-family="JetBrains Mono, monospace" font-size="9">{xmin:.2f}</text>',
        f'<text x="{pad_l + pw}" y="{height - 10}" text-anchor="end" fill="{t["faint"]}" font-family="JetBrains Mono, monospace" font-size="9">{xmax:.2f}</text>',
        f'<text x="{pad_l - 7}" y="{pad_t + 9}" text-anchor="end" fill="{t["faint"]}" font-family="JetBrains Mono, monospace" font-size="9">{ymax:.2f}</text>',
        f'<text x="{pad_l - 7}" y="{pad_t + ph}" text-anchor="end" fill="{t["faint"]}" font-family="JetBrains Mono, monospace" font-size="9">{ymin:.2f}</text>',
    ]

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="display:block" role="img" '
        f'aria-label="Dataset plot with decision surface">'
        f'{"".join(cells)}{"".join(grid)}{frame}{"".join(dots)}{"".join(labels)}</svg>'
    )


def network_svg(network: dict[str, Any], selected: tuple[Any, ...] | None, t: dict[str, str], width: int = 980) -> str:
    sizes = network["layer_sizes"]
    activations = network["activation_functions"]
    max_size = max(sizes)
    height = int(min(720, max(320, 110 + max_size * 26)))
    x_positions = np.linspace(72, width - 72, len(sizes))
    top, bottom = 52, height - 62

    positions: list[list[tuple[float, float]]] = []
    for size, x in zip(sizes, x_positions):
        ys = np.array([(top + bottom) / 2]) if size == 1 else np.linspace(top, bottom, size)
        positions.append([(float(x), float(y)) for y in ys])

    radius = max(9.0, min(18.0, ((bottom - top) / max(1, max_size - 1)) * 0.40)) if max_size > 1 else 15.0

    max_weight = max(
        (abs(float(value)) for matrix in network["weights"] for row in matrix for value in row),
        default=1.0,
    ) or 1.0

    edges: list[str] = []
    for layer, matrix in enumerate(network["weights"]):
        for destination, row in enumerate(matrix):
            for source, value in enumerate(row):
                x1, y1 = positions[layer][source]
                x2, y2 = positions[layer + 1][destination]
                weight = float(value)
                magnitude = min(1.0, abs(weight) / max_weight)
                positive = weight >= 0
                color = t["pos"] if positive else t["neg"]
                dash = "" if positive else ' stroke-dasharray="4 4"'
                stroke_width = 0.55 + magnitude * 2.8
                opacity = 0.13 + magnitude * 0.6
                if selected == ("weight", layer, source, destination):
                    color, stroke_width, opacity, dash = t["text"], 3.2, 1.0, ""
                edges.append(
                    f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                    f'stroke="{color}" stroke-width="{stroke_width:.2f}" opacity="{opacity:.2f}"{dash}>'
                    f'<title>w{layer + 1}: {source + 1}→{destination + 1} = {weight:.5f}</title></line>'
                )

    nodes: list[str] = []
    for layer, layer_nodes in enumerate(positions):
        values = network["activations"][layer]
        local_max = max((abs(float(value)) for value in values), default=1.0) or 1.0
        for index, (x, y) in enumerate(layer_nodes):
            value = float(values[index])
            intensity = min(1.0, abs(value) / local_max)
            base = t["pos"] if value >= 0 else t["neg_fill"]
            fill = _mix(t["node"], base, 0.20 + 0.80 * intensity)
            is_selected = selected == ("node", layer, index)
            stroke = t["text"] if is_selected else t["node_edge"]
            stroke_width = 2.6 if is_selected else 1.2
            font_size = max(6.0, min(10.0, radius * 0.62))
            text_color = _text_on(fill, t)
            nodes.append(
                f'<g><circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="{fill}" '
                f'stroke="{stroke}" stroke-width="{stroke_width}"/>'
                f'<text x="{x:.1f}" y="{y + font_size * 0.35:.1f}" text-anchor="middle" '
                f'fill="{text_color}" font-family="JetBrains Mono, monospace" '
                f'font-size="{font_size:.1f}">{value:+.2f}</text>'
                f'<title>Neuron {layer + 1}.{index + 1} = {value:.5f}</title></g>'
            )
        label = "INPUT" if layer == 0 else "OUTPUT" if layer == len(sizes) - 1 else f"HIDDEN {layer}"
        nodes.append(
            f'<text x="{x_positions[layer]:.1f}" y="{height - 26}" text-anchor="middle" '
            f'fill="{t["muted"]}" font-family="JetBrains Mono, monospace" font-size="10" '
            f'letter-spacing="1.4">{label} · {sizes[layer]}</text>'
        )
        if layer < len(activations):
            nodes.append(
                f'<text x="{x_positions[layer]:.1f}" y="{height - 12}" text-anchor="middle" '
                f'fill="{t["faint"]}" font-family="JetBrains Mono, monospace" font-size="9">'
                f'{activations[layer]}</text>'
            )

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="display:block" role="img" '
        f'aria-label="Neural network visualization">{"".join(edges)}{"".join(nodes)}</svg>'
    )


def loss_chart_svg(history: list[dict[str, float]], t: dict[str, str], width: int = 700, height: int = 230) -> str:
    if not history:
        return '<div class="nl-empty">Train the network to plot its loss curve.</div>'

    points = history
    if len(points) > 420:
        stride = math.ceil(len(points) / 420)
        points = points[::stride] + [points[-1]]

    xs = np.array([float(point["epoch"]) for point in points])
    logs = np.log10(np.array([max(1e-9, float(point["loss"])) for point in points]))
    low, high = float(logs.min()), float(logs.max())
    if high - low < 1e-6:
        high = low + 1.0

    pad_l, pad_r, pad_t, pad_b = 52, 14, 14, 28
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    x_min, x_max = float(xs.min()), float(xs.max())
    if x_max - x_min < 1e-9:
        x_max = x_min + 1.0

    def sx(value: float) -> float:
        return pad_l + (value - x_min) / (x_max - x_min) * pw

    def sy(value: float) -> float:
        return pad_t + (1 - (value - low) / (high - low)) * ph

    coords = [(sx(x), sy(log)) for x, log in zip(xs, logs)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    area = (
        f"M{coords[0][0]:.1f},{pad_t + ph:.1f} L"
        + " L".join(f"{x:.1f},{y:.1f}" for x, y in coords)
        + f" L{coords[-1][0]:.1f},{pad_t + ph:.1f} Z"
    )

    grid: list[str] = []
    for k in range(5):
        value = low + (high - low) * k / 4
        y = sy(value)
        grid.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + pw}" y2="{y:.1f}" '
            f'stroke="{t["grid"]}" stroke-width="1"/>'
        )
        grid.append(
            f'<text x="{pad_l - 7}" y="{y + 3:.1f}" text-anchor="end" fill="{t["faint"]}" '
            f'font-family="JetBrains Mono, monospace" font-size="9">{10 ** value:.2g}</text>'
        )
    for k in range(4):
        value = x_min + (x_max - x_min) * k / 3
        grid.append(
            f'<text x="{sx(value):.1f}" y="{height - 9}" text-anchor="middle" fill="{t["faint"]}" '
            f'font-family="JetBrains Mono, monospace" font-size="9">{int(value):,}</text>'
        )

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Loss over epochs">'
        f'<defs><linearGradient id="nl-area" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{t["accent"]}" stop-opacity="0.35"/>'
        f'<stop offset="100%" stop-color="{t["accent"]}" stop-opacity="0"/>'
        f'</linearGradient></defs>'
        f'{"".join(grid)}'
        f'<path d="{area}" fill="url(#nl-area)"/>'
        f'<polyline points="{line}" fill="none" stroke="{t["accent"]}" stroke-width="2.2" '
        f'stroke-linejoin="round" stroke-linecap="round"/>'
        f'<circle cx="{coords[-1][0]:.1f}" cy="{coords[-1][1]:.1f}" r="3.6" fill="{t["accent"]}"/>'
        f'</svg>'
    )


# ---------------------------------------------------------------------------
# Small HTML helpers
# ---------------------------------------------------------------------------


def section_label(number: str, title: str) -> str:
    number_html = f'<span class="num">{number}</span>' if number else ""
    return f'<div class="nl-sec">{number_html}<span class="title">{title}</span></div>'


def panel_head(title: str, subtitle: str = "", right: str = "") -> str:
    subtitle_html = f'<div class="sub">{subtitle}</div>' if subtitle else ""
    right_html = f'<div class="nl-tag">{right}</div>' if right else ""
    return f'<div class="nl-panel-head"><div><h3>{title}</h3>{subtitle_html}</div>{right_html}</div>'


def metric_html(label: str, value: str, hint: str = "", tone: str = "") -> str:
    hint_html = f'<div class="h">{hint}</div>' if hint else ""
    return (
        f'<div class="nl-metric {tone}"><div class="k">{label}</div>'
        f'<div class="v">{value}</div>{hint_html}</div>'
    )


# ---------------------------------------------------------------------------
# UI sections
# ---------------------------------------------------------------------------


def keep_dataset_selected() -> None:
    if st.session_state.get("dataset_choice") is None:
        st.session_state.dataset_choice = st.session_state.applied_config["dataset"]


def render_topbar(t: dict[str, str]) -> None:
    brand_col, chip_col = st.columns([8, 2], vertical_alignment="center")
    with brand_col:
        st.markdown(
            '<div class="nl-brand"><span class="mark">'
            '<svg viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="1.8" stroke-linecap="round">'
            '<circle cx="5" cy="12" r="2.1"/><circle cx="19" cy="6" r="2.1"/><circle cx="19" cy="18" r="2.1"/>'
            '<path d="M7 11l10-4M7 13l10 4"/></svg></span>'
            "NeuralLab <small>· transparent learning</small></div>",
            unsafe_allow_html=True,
        )
    with chip_col:
        st.markdown(
            '<div style="text-align:right"><span class="nl-chip">'
            '<span class="dot"></span>live NumPy engine</span></div>',
            unsafe_allow_html=True,
        )


def render_hero() -> None:
    st.markdown(
        '<section class="nl-hero">'
        '<div class="nl-eyebrow"><span class="dot"></span>Interactive neural network playground</div>'
        '<h1>See how a network <span class="grad">learns</span>.</h1>'
        "<p>Pick a dataset, shape the architecture, and watch every weight update. "
        "Everything you see is computed live by a small NumPy engine — no black box.</p>"
        '<div class="nl-hero-chips">'
        '<span class="nl-chip">6 datasets</span>'
        '<span class="nl-chip">live backpropagation</span>'
        '<span class="nl-chip">gradient-checked</span>'
        "</div></section>",
        unsafe_allow_html=True,
    )


def render_dataset_control(t: dict[str, str]) -> None:
    current = st.session_state.applied_config["dataset"]
    with st.container(border=True, key="card_problem"):
        head, body = st.columns([0.82, 2.4], gap="large")
        with head:
            st.markdown(section_label("01", "Problem"), unsafe_allow_html=True)
            st.markdown(f'<p class="nl-copy">{DATASET_COPY[current]["blurb"]}</p>', unsafe_allow_html=True)
        with body:
            choice = st.segmented_control(
                "Dataset",
                list(DATASET_META),
                default=current,
                format_func=lambda name: DATASET_COPY[name]["title"],
                key="dataset_choice",
                label_visibility="collapsed",
                on_change=keep_dataset_selected,
            )
            if choice is None:
                choice = current
            if choice != current:
                config = preset_config(choice, st.session_state.applied_config["seed"])
                st.session_state.applied_config = config
                st.session_state.draft_config = copy.deepcopy(config)
                st.session_state.model_state = configure_model(config)
                st.session_state.model_signature = config_signature(config)
                st.session_state.selected_visual = None
                st.session_state.cfg_nonce += 1
                st.rerun()


def render_architecture_control(t: dict[str, str]) -> None:
    with st.container(border=True, key="card_architecture"):
        st.markdown(section_label("02", "Architecture"), unsafe_allow_html=True)
        draft = st.session_state.draft_config
        nonce = st.session_state.cfg_nonce

        count = int(
            st.number_input(
                "Hidden layers",
                min_value=0,
                max_value=5,
                value=len(draft["hidden_layers"]),
                step=1,
                key=f"layers_{nonce}",
            )
        )
        if count != len(draft["hidden_layers"]):
            layers = draft["hidden_layers"]
            if count > len(layers):
                layers = layers + [
                    {"neurons": 4, "activation": "tanh"} for _ in range(count - len(layers))
                ]
            draft["hidden_layers"] = layers[:count]

        for index, layer in enumerate(draft["hidden_layers"]):
            left, right = st.columns([1, 1.15], gap="small")
            with left:
                layer["neurons"] = int(
                    st.number_input(
                        f"Layer {index + 1} · neurons",
                        min_value=1,
                        max_value=32,
                        value=int(layer["neurons"]),
                        step=1,
                        key=f"neurons_{nonce}_{index}",
                    )
                )
            with right:
                choices = sorted(ACTIVATIONS)
                layer["activation"] = st.selectbox(
                    f"Layer {index + 1} · activation",
                    choices,
                    index=choices.index(layer["activation"]) if layer["activation"] in choices else 0,
                    key=f"act_{nonce}_{index}",
                )

        output = "sigmoid" if draft["dataset"] != "linear" else "linear"
        loss_name = "BCE" if output == "sigmoid" else "MSE"
        st.markdown(
            f'<p class="nl-hint">Output layer: <b>{output}</b> · {loss_name} loss, chosen automatically.</p>',
            unsafe_allow_html=True,
        )


def render_training_control(t: dict[str, str]) -> None:
    with st.container(border=True, key="card_training_config"):
        st.markdown(section_label("03", "Training"), unsafe_allow_html=True)
        draft = st.session_state.draft_config
        nonce = st.session_state.cfg_nonce

        row1, row2 = st.columns(2, gap="small")
        with row1:
            draft["learning_rate"] = float(
                st.number_input(
                    "Learning rate",
                    min_value=0.001,
                    max_value=10.0,
                    value=float(draft["learning_rate"]),
                    step=0.05,
                    format="%.3f",
                    key=f"lr_{nonce}",
                )
            )
        with row2:
            draft["epochs"] = int(
                st.number_input(
                    "Epochs",
                    min_value=1,
                    max_value=10000,
                    value=int(draft["epochs"]),
                    step=100,
                    key=f"epochs_{nonce}",
                )
            )
        row3, row4 = st.columns(2, gap="small")
        with row3:
            draft["batch_size"] = int(
                st.number_input(
                    "Batch size",
                    min_value=1,
                    max_value=256,
                    value=int(draft["batch_size"]),
                    step=1,
                    key=f"batch_{nonce}",
                )
            )
        with row4:
            draft["seed"] = int(
                st.number_input(
                    "Random seed",
                    min_value=0,
                    max_value=2_147_483_647,
                    value=int(draft["seed"]),
                    step=1,
                    key=f"seed_{nonce}",
                )
            )
        st.session_state.draft_config = draft

        changed = config_signature(draft) != st.session_state.model_signature
        if changed:
            st.markdown(
                '<div class="nl-draft">Unsaved changes — apply to rebuild the network.</div>',
                unsafe_allow_html=True,
            )
        if st.button(
            "Apply configuration",
            type="primary" if changed else "secondary",
            use_container_width=True,
            disabled=not changed,
            key="apply_config",
        ):
            st.session_state.applied_config = copy.deepcopy(draft)
            st.session_state.model_state = configure_model(st.session_state.applied_config)
            st.session_state.model_signature = config_signature(st.session_state.applied_config)
            st.session_state.selected_visual = None
            st.session_state.cfg_nonce += 1
            st.rerun()


def render_diagnostics(t: dict[str, str]) -> None:
    with st.container(border=True, key="card_diagnostics"):
        st.markdown(section_label("", "Diagnostics"), unsafe_allow_html=True)
        st.markdown(
            '<p class="nl-copy">Finite-difference check of the hand-written backpropagation.</p>',
            unsafe_allow_html=True,
        )
        if st.button("Run gradient check", use_container_width=True, key="gradient_check"):
            st.session_state.grad = gradient_check()
        diagnostic = st.session_state.get("grad")
        if diagnostic:
            passed = bool(diagnostic["passed"])
            tone = "pos" if passed else "neg"
            message = "Backprop matches finite differences." if passed else "Review the gradients."
            st.markdown(
                f'<div class="nl-readout {tone}"><div class="k">Relative error</div>'
                f'<div class="v">{diagnostic["relative_error"]:.2e}</div>'
                f'<p class="nl-hint">{message}</p></div>',
                unsafe_allow_html=True,
            )


def render_dataset_panel(state: dict[str, Any], config: dict[str, Any], t: dict[str, str]) -> None:
    with st.container(border=True, key="card_dataset"):
        meta = state["meta"]
        index = min(state["selected_index"], len(state["X"]) - 1)
        prediction = float(state["model"].forward(state["X"][[index]])[0, 0])
        target = float(state["y"][index, 0])

        st.markdown(
            panel_head(
                "Dataset",
                f'{DATASET_COPY[meta["name"]]["title"]} · {meta["samples"]} samples',
                f'{meta["features"]} → {meta["outputs"]}',
            ),
            unsafe_allow_html=True,
        )
        st.markdown(dataset_plot_svg(state, t), unsafe_allow_html=True)
        st.markdown(
            '<div class="nl-tags">'
            f'<span class="nl-tag">task <b>{meta["task"]}</b></span>'
            f'<span class="nl-tag">features <b>{meta["features"]}</b></span>'
            f'<span class="nl-tag">samples <b>{meta["samples"]}</b></span>'
            f'<span class="nl-tag">loss <b>{"BCE" if meta["task"] == "classification" else "MSE"}</b></span>'
            "</div>",
            unsafe_allow_html=True,
        )

        if meta["task"] == "classification":
            st.markdown(
                '<div class="nl-legend">'
                f'<span><i style="border-color:{t["pos"]}"></i> class 1 region</span>'
                f'<span><i style="border-color:{t["neg"]}"></i> class 0 region</span>'
                f'<span style="color:{t["faint"]}">outline = selected sample</span></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="nl-legend">'
                f'<span><i style="border-color:{t["accent"]}"></i> model fit</span>'
                f'<span><i style="border-color:{t["pos"]}"></i> samples</span>'
                f'<span style="color:{t["faint"]}">outline = selected sample</span></div>',
                unsafe_allow_html=True,
            )

        chosen = st.slider(
            "Inspect sample",
            min_value=1,
            max_value=int(meta["samples"]),
            value=index + 1,
            key=f"sample_{meta['name']}",
        ) - 1
        if chosen != index:
            state["selected_index"] = chosen
            st.rerun()

        if meta["task"] == "classification":
            good = (prediction > 0.5) == (target > 0.5)
            tone = "pos" if good else "neg"
            verdict = "correct" if good else "wrong"
            st.markdown(
                f'<div class="nl-readout {tone}"><div class="k">Selected sample · prediction</div>'
                f'<div class="v">{prediction:.4f} '
                f'<span style="color:{t["muted"]};font-size:.72rem">/ target {target:.0f}</span></div>'
                f'<p class="nl-hint">Classified as <b>{1 if prediction > 0.5 else 0}</b> · {verdict}</p></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="nl-readout"><div class="k">Selected sample · prediction</div>'
                f'<div class="v">{prediction:.4f} '
                f'<span style="color:{t["muted"]};font-size:.72rem">/ target {target:.4f}</span></div>'
                f'<p class="nl-hint">Absolute error <b>{abs(prediction - target):.4f}</b></p></div>',
                unsafe_allow_html=True,
            )


def render_network_panel(snap: dict[str, Any], t: dict[str, str]) -> None:
    with st.container(border=True, key="card_network"):
        network = snap["network"]
        architecture = " → ".join(str(size) for size in network["layer_sizes"])
        st.markdown(panel_head("Network", architecture, "selected sample"), unsafe_allow_html=True)
        st.markdown(network_svg(network, st.session_state.selected_visual, t), unsafe_allow_html=True)
        st.markdown(
            '<div class="nl-legend">'
            f'<span><i style="border-color:{t["pos"]}"></i> positive weight</span>'
            f'<span><i class="dash" style="border-color:{t["neg"]}"></i> negative weight</span>'
            f'<span><i style="border-color:{t["accent"]}"></i> thickness = magnitude</span>'
            f'<span style="color:{t["faint"]}">node fill = activation</span></div>',
            unsafe_allow_html=True,
        )


def train(
    state: dict[str, Any],
    config: dict[str, Any],
    progress: Any,
    status_box: Any,
    chart_box: Any,
    t: dict[str, str],
) -> None:
    model: NeuralNetwork = state["model"]
    rng = np.random.default_rng(int(config["seed"]))
    X, y = state["X"], state["y"]
    epochs = int(config["epochs"])
    batch = max(1, min(int(config["batch_size"]), len(X)))
    update_every = max(1, epochs // 70)

    for epoch in range(1, epochs + 1):
        indices = rng.permutation(len(X))
        for start in range(0, len(indices), batch):
            chunk = indices[start : start + batch]
            model.train_batch(X[chunk], y[chunk], float(config["learning_rate"]))
        predictions = model.forward(X)
        state["history"].append({"epoch": float(epoch), "loss": float(model.loss(y, predictions))})
        state["epoch"] = epoch
        if epoch == 1 or epoch == epochs or epoch % update_every == 0:
            loss = state["history"][-1]["loss"]
            progress.progress(epoch / epochs, text=f"Epoch {epoch:,} of {epochs:,}")
            status_box.markdown(
                '<div class="nl-live"><span class="nl-status live"><span class="pulse"></span>Training</span>'
                f'<span class="nl-live-k">loss</span><b>{loss:.6f}</b>'
                f'<span class="nl-live-k">epoch</span><b>{epoch:,}</b></div>',
                unsafe_allow_html=True,
            )
            chart_box.markdown(loss_chart_svg(state["history"], t), unsafe_allow_html=True)
            time.sleep(0.003)

    progress.progress(1.0, text=f"Completed {epochs:,} epochs")
    status_box.markdown(
        '<div class="nl-live"><span class="nl-status done">Complete</span>'
        f'<span class="nl-live-k">final loss</span><b>{state["history"][-1]["loss"]:.6f}</b></div>',
        unsafe_allow_html=True,
    )


def render_training_panel(
    state: dict[str, Any], config: dict[str, Any], snap: dict[str, Any], t: dict[str, str]
) -> None:
    with st.container(border=True, key="card_training"):
        status = snap["status"]
        epoch, total = status["epoch"], status["total_epochs"]
        if epoch <= 0:
            pill = '<span class="nl-status ready">Ready</span>'
            hint = "Start with the recommended architecture, then train."
        elif epoch >= total:
            pill = '<span class="nl-status done">Complete</span>'
            hint = "Training finished. Inspect a neuron or connection below."
        else:
            pill = '<span class="nl-status live"><span class="pulse"></span>Training</span>'
            hint = "Training in progress."

        st.markdown(panel_head("Training", f"{epoch:,} / {total:,} epochs"), unsafe_allow_html=True)
        st.markdown(
            '<div class="nl-metrics">'
            + metric_html("Epoch", f"{epoch:,}", f"of {total:,}")
            + metric_html("Loss", fmt(status["loss"], 6), "current", "accent")
            + metric_html(
                snap["metrics"]["score_label"],
                snap["metrics"]["score_value"],
                "on full dataset",
                "pos",
            )
            + "</div>",
            unsafe_allow_html=True,
        )
        st.progress(status["progress"], text=f'{status["progress"] * 100:.0f}% complete')
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:.6rem;margin:.2rem 0 .55rem">'
            f'{pill}<span class="nl-hint" style="margin:0">{hint}</span></div>',
            unsafe_allow_html=True,
        )

        applied = config_signature(st.session_state.draft_config) == st.session_state.model_signature
        train_col, reset_col = st.columns([1.6, 1], gap="small")
        with train_col:
            train_clicked = st.button(
                "Train network",
                type="primary",
                use_container_width=True,
                disabled=not applied,
                key="train_network",
            )
        with reset_col:
            reset_clicked = st.button("Reset", use_container_width=True, key="reset_network")

        if reset_clicked:
            st.session_state.model_state = configure_model(st.session_state.applied_config)
            st.session_state.selected_visual = None
            st.rerun()
        if train_clicked:
            progress = st.progress(0.0, text="Preparing training")
            live = st.empty()
            chart = st.empty()
            train(state, config, progress, live, chart, t)
            st.rerun()

        st.markdown('<div class="nl-hint" style="margin:.1rem 0 .2rem">Loss over time · log scale</div>', unsafe_allow_html=True)
        st.markdown(loss_chart_svg(state["history"], t), unsafe_allow_html=True)


def render_inspector_panel(
    state: dict[str, Any], snap: dict[str, Any], config: dict[str, Any], t: dict[str, str]
) -> None:
    with st.container(border=True, key="card_inspect"):
        network = snap["network"]
        sizes = network["layer_sizes"]
        signature = "-".join(str(size) for size in sizes)

        st.markdown(panel_head("Inspect", "values from the live forward pass"), unsafe_allow_html=True)
        kind = st.segmented_control(
            "Inspect",
            ["Neuron", "Connection"],
            default="Neuron",
            key="inspect_kind",
            label_visibility="collapsed",
        )
        if kind is None:
            kind = "Neuron"

        if kind == "Neuron":
            layer = st.selectbox(
                "Layer",
                range(len(sizes)),
                format_func=lambda value: "Input"
                if value == 0
                else "Output"
                if value == len(sizes) - 1
                else f"Hidden {value}",
                key=f"insp_layer_{signature}",
            )
            index = st.selectbox(
                "Neuron",
                range(sizes[layer]),
                format_func=lambda value: f"Neuron {value + 1}",
                key=f"insp_neuron_{signature}_{layer}",
            )
            value = float(network["activations"][layer][index])
            function = network["activation_functions"][layer]
            tone = "pos" if value >= 0 else "neg"
            st.markdown(
                f'<div class="nl-readout {tone}"><div class="k">Activation · {function}</div>'
                f'<div class="v">{value:+.5f}</div>'
                f'<div class="nl-bar"><span style="width:{min(1.0, abs(value)) * 100:.1f}%"></span></div>'
                f'<p class="nl-hint">Emitted by this neuron for the selected sample.</p></div>',
                unsafe_allow_html=True,
            )
            if layer > 0:
                bias = float(network["biases"][layer][index])
                st.markdown(
                    f'<div class="nl-readout"><div class="k">Bias</div>'
                    f'<div class="v">{bias:+.5f}</div></div>',
                    unsafe_allow_html=True,
                )
            selected = ("node", layer, index)
        else:
            layers = list(range(len(sizes) - 1))
            layer = st.selectbox(
                "Connection layer",
                layers,
                format_func=lambda value: f"Layer {value + 1} → {value + 2}",
                key=f"insp_conn_layer_{signature}",
            )
            source = st.selectbox(
                "Source neuron",
                range(sizes[layer]),
                format_func=lambda value: f"Neuron {value + 1}",
                key=f"insp_source_{signature}_{layer}",
            )
            destination = st.selectbox(
                "Destination neuron",
                range(sizes[layer + 1]),
                format_func=lambda value: f"Neuron {value + 1}",
                key=f"insp_dest_{signature}_{layer}_{source}",
            )
            weight = float(network["weights"][layer][destination][source])
            update = network["updates"][layer]
            before = float(update["before"][destination][source])
            gradient = float(update["gradient"][destination][source])
            after = float(update["after"][destination][source])
            delta = after - before

            st.markdown(
                f'<div class="nl-readout"><div class="k">Weight · layer {layer + 1}</div>'
                f'<div class="v">{weight:+.6f}</div>'
                f'<p class="nl-hint">Neuron {source + 1} → neuron {destination + 1}</p></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="nl-metrics" style="grid-template-columns:1fr 1fr">'
                + metric_html("Gradient", fmt(gradient, 6), "", "accent")
                + metric_html("Δ weight", f"{delta:+.6f}", "last update", "pos" if delta >= 0 else "neg")
                + "</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="nl-metrics" style="grid-template-columns:1fr 1fr">'
                + metric_html("Before", fmt(before, 6))
                + metric_html("After", fmt(after, 6))
                + "</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<p class="nl-hint">Update rule: w ← w − {config["learning_rate"]:.3f} · gradient</p>',
                unsafe_allow_html=True,
            )
            selected = ("weight", layer, source, destination)

        if st.session_state.selected_visual != selected:
            st.session_state.selected_visual = selected
            st.rerun()


def render_footer() -> None:
    st.markdown(
        '<div class="nl-footer"><span><b>NeuralLab</b> · real values, real training, no black box.</span>'
        "<span>Engine: NumPy · UI: Streamlit</span></div>",
        unsafe_allow_html=True,
    )


def init_state() -> None:
    ss = st.session_state
    if "applied_config" not in ss:
        config = default_config()
        ss.applied_config = config
        ss.draft_config = copy.deepcopy(config)
        ss.model_state = configure_model(config)
        ss.model_signature = config_signature(config)
        ss.selected_visual = None
        ss.cfg_nonce = 0
        ss.grad = None


def main() -> None:
    init_state()
    t = tokens()
    inject_css(t)

    render_topbar(t)
    render_hero()
    render_dataset_control(t)

    state = st.session_state.model_state
    config = st.session_state.applied_config
    snap = snapshot(state, config)

    controls, workbench = st.columns([0.94, 2.06], gap="large")
    with controls:
        render_architecture_control(t)
        render_training_control(t)
        render_diagnostics(t)
        render_inspector_panel(state, snap, config, t)

    with workbench:
        render_dataset_panel(state, config, t)
        render_network_panel(snap, t)
        render_training_panel(state, config, snap, t)

    render_footer()


if __name__ == "__main__":
    main()
