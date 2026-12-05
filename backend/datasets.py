"""Deterministic, small datasets used by NeuralLab."""

from __future__ import annotations

from typing import Any

import numpy as np


DATASET_META: dict[str, dict[str, Any]] = {
    "and": {"label": "AND gate", "task": "classification", "features": 2, "outputs": 1},
    "or": {"label": "OR gate", "task": "classification", "features": 2, "outputs": 1},
    "xor": {"label": "XOR gate", "task": "classification", "features": 2, "outputs": 1},
    "circle": {"label": "Concentric circle", "task": "classification", "features": 2, "outputs": 1},
    "spiral": {"label": "Two-arm spiral", "task": "classification", "features": 2, "outputs": 1},
    "linear": {"label": "Simple linear regression", "task": "regression", "features": 1, "outputs": 1},
}


def make_dataset(name: str, seed: int = 7) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    key = name.lower()
    if key not in DATASET_META:
        raise ValueError(f"Unknown dataset: {name}")
    rng = np.random.default_rng(seed)
    if key in {"and", "or", "xor"}:
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
        if key == "and":
            y = np.array([[0], [0], [0], [1]], dtype=float)
        elif key == "or":
            y = np.array([[0], [1], [1], [1]], dtype=float)
        else:
            y = np.array([[0], [1], [1], [0]], dtype=float)
    elif key == "circle":
        angles = rng.uniform(0.0, 2.0 * np.pi, 180)
        radii = np.sqrt(rng.uniform(0.04, 1.0, 180))
        X = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
        y = (radii > 0.58).astype(float).reshape(-1, 1)
    elif key == "spiral":
        points_per_arm = 100
        theta = np.linspace(0.2, 2.4 * np.pi, points_per_arm)
        radius = np.linspace(0.06, 1.0, points_per_arm)
        arm_a = np.column_stack([radius * np.cos(theta), radius * np.sin(theta)])
        arm_b = np.column_stack([radius * np.cos(theta + np.pi), radius * np.sin(theta + np.pi)])
        X = np.vstack([arm_a, arm_b]) + rng.normal(0.0, 0.025, size=(200, 2))
        y = np.vstack([np.zeros((points_per_arm, 1)), np.ones((points_per_arm, 1))])
    else:
        X = np.linspace(-1.0, 1.0, 96).reshape(-1, 1)
        y = 2.5 * X - 0.7 + rng.normal(0.0, 0.045, size=X.shape)

    meta = {**DATASET_META[key], "name": key, "samples": int(len(X))}
    meta["preview"] = [
        {"input": [round(float(value), 4) for value in row], "output": round(float(target[0]), 4)}
        for row, target in zip(X[:12], y[:12])
    ]
    meta["input_range"] = [round(float(np.min(X)), 4), round(float(np.max(X)), 4)]
    meta["output_range"] = [round(float(np.min(y)), 4), round(float(np.max(y)), 4)]
    return X, y, meta


def list_dataset_summaries(seed: int = 7) -> list[dict[str, Any]]:
    return [make_dataset(name, seed)[2] for name in DATASET_META]
