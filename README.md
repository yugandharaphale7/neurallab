# NeuralLab

NeuralLab is an interactive neural-network playground for seeing how a small model learns instead of treating the model as a black box. Configure a dataset and hidden layers, run real NumPy training, and click neurons or connections to inspect the values emitted by the backend.

## What is included

The MVP supports binary AND, OR, XOR, concentric-circle, and two-arm spiral datasets, plus a simple linear-regression dataset. Hidden layers are configurable up to five layers and twelve neurons per layer, with ReLU, sigmoid, tanh, or linear activations. Classification automatically uses a sigmoid output with binary cross-entropy; regression uses a linear output with mean squared error.

The FastAPI service owns the model and exposes snapshots containing activations, weights, biases, latest gradients, optimizer before/after values, epoch, loss, selected sample, and training history. The React client only renders those snapshots. Training runs in a background thread, so the API continues responding while the loss trace updates.

The project intentionally does not include CSV uploads, softmax/multiclass classification, experiment persistence, authentication, cloud deployment, or GitHub repository operations.

## Requirements

- Python 3.11+ with `pip`
- Node.js 18+ with `npm`

## Run locally

From the project root:

```bash
python3 -m pip install -r requirements.txt
npm --prefix frontend install
```

Start the backend in one terminal:

```bash
uvicorn backend.app:app --reload --host 0.0.0.0 --port 8000
```

Start the frontend in another terminal:

```bash
npm --prefix frontend run dev
```

Open the Vite URL shown in the terminal. The Vite server proxies `/api` calls to FastAPI on port 8000. In the managed project preview, the two processes are declared through the project runtime configuration.

## Validate

Run the engine tests from the repository root:

```bash
python3 -m pytest -q
```

The suite covers numerical gradient checking, XOR convergence, controlled loss reduction, and linear regression. The running app also exposes `GET /api/diagnostics/gradient-check`, which returns the relative finite-difference error and a pass flag.

The frontend can be bundled with:

```bash
npm --prefix frontend run build
```

## API outline

- `GET /api/health` — service health check.
- `GET /api/datasets` — dataset metadata and preview rows.
- `GET /api/session` — current model snapshot and trace.
- `POST /api/session` — create a real model from dataset/architecture/hyperparameters.
- `POST /api/session/train` — start background training.
- `POST /api/session/reset` — reinitialize from the current seed/configuration.
- `POST /api/session/sample` — choose the sample whose activation values are shown.
- `GET /api/diagnostics/gradient-check` — run the numerical diagnostic.

## Architecture

`backend/engine.py` is framework-free NumPy and contains the math. `backend/datasets.py` generates deterministic datasets. `backend/app.py` adds validation, a lock-protected session, background training, and JSON snapshots. `frontend/src/App.jsx` renders the three-rail instrument panel, SVG topology, Recharts loss trace, dataset preview, and provenance-aware inspectors. `frontend/src/styles.css` contains the dark scientific-instrument visual system.
