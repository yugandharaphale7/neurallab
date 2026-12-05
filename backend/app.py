"""FastAPI surface for the NeuralLab interactive laboratory."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .datasets import DATASET_META, list_dataset_summaries, make_dataset
from .engine import ACTIVATIONS, LOSSES, NeuralNetwork, gradient_check


class HiddenLayer(BaseModel):
    neurons: int = Field(4, ge=1, le=12)
    activation: str = "tanh"


class SessionConfig(BaseModel):
    dataset: str = "xor"
    hidden_layers: list[HiddenLayer] = Field(default_factory=lambda: [HiddenLayer()])
    learning_rate: float = Field(0.8, gt=0.0, le=10.0)
    epochs: int = Field(1200, ge=1, le=10000)
    batch_size: int = Field(4, ge=1, le=256)
    seed: int = Field(7, ge=0, le=2_147_483_647)


class SampleSelection(BaseModel):
    index: int = Field(0, ge=0)


class SessionState:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.dataset_name = "xor"
        self.config: dict[str, Any] = {}
        self.X = np.empty((0, 0))
        self.y = np.empty((0, 0))
        self.meta: dict[str, Any] = {}
        self.model: NeuralNetwork | None = None
        self.selected_index = 0
        self.history: list[dict[str, float]] = []
        self.epoch = 0
        self.training = False
        self.error: str | None = None
        self.thread: threading.Thread | None = None
        self._configure_unlocked(SessionConfig().model_dump())

    def _validate_config(self, config: dict[str, Any]) -> None:
        hidden = config.get("hidden_layers", [])
        if len(hidden) > 5:
            raise ValueError("At most five hidden layers are allowed")
        if config["dataset"] not in DATASET_META:
            raise ValueError("Unknown dataset")
        for layer in hidden:
            if layer["activation"] not in ACTIVATIONS:
                raise ValueError(f"Hidden activation must be one of {sorted(ACTIVATIONS)}")
            if not 1 <= layer["neurons"] <= 12:
                raise ValueError("Hidden layers support between 1 and 12 neurons")

    def _configure_unlocked(self, config: dict[str, Any]) -> None:
        self._validate_config(config)
        self.dataset_name = config["dataset"]
        self.X, self.y, self.meta = make_dataset(self.dataset_name, config["seed"])
        output_activation = "sigmoid" if self.meta["task"] == "classification" else "linear"
        loss_name = "bce" if self.meta["task"] == "classification" else "mse"
        hidden = config["hidden_layers"]
        sizes = [self.meta["features"], *[layer["neurons"] for layer in hidden], self.meta["outputs"]]
        activations = [layer["activation"] for layer in hidden] + [output_activation]
        self.model = NeuralNetwork(sizes, activations, loss_name, seed=config["seed"])
        self.config = config
        self.selected_index = 0
        self.history = []
        self.epoch = 0
        self.error = None
        self.model.forward(self.X[[self.selected_index]])

    def configure(self, config: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.training:
                raise RuntimeError("Stop training before changing the model configuration")
            self._configure_unlocked(config)
            return self.snapshot_unlocked()

    def reset(self) -> dict[str, Any]:
        with self.lock:
            if self.training:
                raise RuntimeError("Stop training before resetting")
            self._configure_unlocked(self.config)
            return self.snapshot_unlocked()

    def select_sample(self, index: int) -> dict[str, Any]:
        with self.lock:
            if not 0 <= index < len(self.X):
                raise ValueError(f"Sample index must be between 0 and {len(self.X) - 1}")
            self.selected_index = index
            assert self.model is not None
            self.model.forward(self.X[[index]])
            return self.snapshot_unlocked()

    def start_training(self) -> None:
        with self.lock:
            if self.training:
                raise RuntimeError("Training is already running")
            if self.model is None:
                raise RuntimeError("Configure a model before training")
            self.training = True
            self.error = None
            self.thread = threading.Thread(target=self._train_loop, name="neurallab-training", daemon=True)
            self.thread.start()

    def _train_loop(self) -> None:
        try:
            seed = int(self.config["seed"])
            rng = np.random.default_rng(seed)
            target_epochs = int(self.config["epochs"])
            batch_size = min(int(self.config["batch_size"]), len(self.X))
            learning_rate = float(self.config["learning_rate"])
            for epoch in range(1, target_epochs + 1):
                indices = rng.permutation(len(self.X))
                for start in range(0, len(indices), batch_size):
                    batch = indices[start : start + batch_size]
                    with self.lock:
                        assert self.model is not None
                        self.model.train_batch(self.X[batch], self.y[batch], learning_rate)
                with self.lock:
                    assert self.model is not None
                    predictions = self.model.forward(self.X)
                    current_loss = self.model.loss(self.y, predictions)
                    self.history.append({"epoch": float(epoch), "loss": current_loss})
                    self.epoch = epoch
                    self.model.forward(self.X[[self.selected_index]])
                time.sleep(0.004)
        except Exception as exc:  # surfaced in the snapshot rather than hidden
            with self.lock:
                self.error = str(exc)
        finally:
            with self.lock:
                self.training = False

    def snapshot_unlocked(self) -> dict[str, Any]:
        assert self.model is not None
        current_prediction = self.model.forward(self.X[[self.selected_index]])
        model_snapshot = self.model.snapshot(0)
        return {
            "status": {
                "training": self.training,
                "epoch": self.epoch,
                "total_epochs": int(self.config.get("epochs", 0)),
                "loss": self.history[-1]["loss"] if self.history else float(self.model.loss(self.y, self.model.forward(self.X))),
                "error": self.error,
                "progress": self.epoch / max(1, int(self.config.get("epochs", 1))),
            },
            "config": self.config,
            "dataset": {
                **self.meta,
                "selected_index": self.selected_index,
                "selected_input": self.X[self.selected_index].tolist(),
                "selected_target": self.y[self.selected_index].tolist(),
                "selected_prediction": current_prediction[0].tolist(),
            },
            "history": self.history[-600:],
            "network": model_snapshot,
        }

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return self.snapshot_unlocked()


state = SessionState()
app = FastAPI(title="NeuralLab API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def to_config_dict(config: SessionConfig) -> dict[str, Any]:
    return config.model_dump()


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "neurallab"}


@app.get("/api/datasets")
def datasets() -> list[dict[str, Any]]:
    return list_dataset_summaries()


@app.get("/api/session")
def get_session() -> dict[str, Any]:
    return state.snapshot()


@app.post("/api/session")
def configure_session(config: SessionConfig) -> dict[str, Any]:
    try:
        return state.configure(to_config_dict(config))
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/session/reset")
def reset_session() -> dict[str, Any]:
    try:
        return state.reset()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/session/train")
def train_session() -> dict[str, Any]:
    try:
        state.start_training()
        return {"started": True}
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/session/sample")
def select_sample(selection: SampleSelection) -> dict[str, Any]:
    try:
        return state.select_sample(selection.index)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/diagnostics/gradient-check")
def diagnostic_gradient_check() -> dict[str, float | bool]:
    return gradient_check()
