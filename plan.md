# NeuralLab implementation plan

## Product shape
NeuralLab is a local-first scientific instrument for inspecting how a small neural network learns. A FastAPI service owns all dataset generation, model math, training state, and snapshots. A React/Vite client renders only the returned snapshots, with SVG for the network and Recharts for the loss history.

## Implementation approach
- `backend/engine.py` contains a framework-free NumPy dense network with forward propagation, cached activations, backpropagation, SGD/mini-batch updates, ReLU/Sigmoid/Tanh/Linear activations, MSE/BCE losses, numerical gradient checking, and optimizer before/after tracking.
- `backend/datasets.py` contains deterministic synthetic AND, OR, XOR, Circle, Spiral, and linear-regression generators plus compact previews and dataset metadata.
- `backend/app.py` exposes session, dataset, training, reset, sample-selection, health, and diagnostic endpoints. A guarded background thread trains one configured model while GET requests continue to return snapshots.
- `frontend/src/App.jsx` owns configuration controls, polling, inspectors, SVG network rendering, dataset preview, and training dashboard. `frontend/src/styles.css` establishes the dark laboratory visual system.
- `tests/test_engine.py` verifies gradient correctness, XOR convergence, loss reduction, and linear regression before UI work is considered complete.

## Project structure
```
backend/
  engine.py       NumPy model and mathematical diagnostics
  datasets.py     deterministic synthetic datasets
  app.py          FastAPI session/training API
frontend/
  src/App.jsx     interactive client
  src/styles.css  laboratory interface styling
  src/main.jsx    React entry point
  public/         route manifest
  vite.config.js  Vite dev server and API proxy
tests/test_engine.py
README.md
requirements.txt
package.json
```

## Design direction

### Three styles considered
1. **Instrument-panel brutalism (0.07)** — dense but calm, with cyan measurement lines and amber warnings.
2. **Midnight observatory (0.04)** — sparse celestial surfaces with violet data traces.
3. **Paper-and-ink lab notebook (0.06)** — warm paper surfaces and monospaced annotations.

**Chosen direction: instrument-panel brutalism.**

- **Design movement:** contemporary scientific instrumentation UI, translated into a dark, responsive web workbench rather than a generic admin dashboard.
- **Core principles:** every value is inspectable; hierarchy comes from typography and dividers; motion indicates live computation; color carries data meaning.
- **Color philosophy:** near-black graphite backgrounds keep attention on the network, electric cyan signals active/positive states, coral marks negative weights and errors, and amber flags the optimizer's most recent movement.
- **Layout paradigm:** a three-rail workbench: controls on the left, the network as the central instrument, inspector and telemetry on the right, with a full-width trace strip below.
- **Signature elements:** a cyan `NL` mark with a three-node glyph, uppercase micro-labels with hairline rules, and small monospace readouts that feel like test equipment.
- **Interaction philosophy:** changes are immediate and reversible; selected neurons/connections stay visibly latched; controls explain constraints inline instead of hiding them behind dialogs.
- **Animation:** subtle node pulses and trace transitions only while training; no decorative motion when idle; progress changes should remain readable at a glance.
- **Typography system:** Inter for interface text and IBM Plex Mono for metrics, code-like labels, and values. Large headings are compact and letter-spaced; body copy stays short and high contrast.
- **Brand essence:** a transparent neural-network workbench for students and experimenters who want to see the math, not just the score. Personality: precise, curious, candid.
- **Brand voice:** headings are direct (“Watch the update happen.”); CTAs are technical and active (“Run training”); microcopy explains provenance (“Values below are from the latest backend snapshot.”).
- **Wordmark & logo:** `NeuralLab` is paired with a compact three-node circuit mark that resolves into an `N` shape, used in the header and empty states.
- **Signature brand color:** electric cyan `#54e5ff`, reserved for selected structure, live telemetry, and the NeuralLab mark.

## Serving and dependencies
The project runs two foreground processes through the managed runtime: Vite on port 3000 for the preview and Uvicorn on port 8000 for FastAPI. Vite proxies `/api` requests to the backend. Python dependencies are limited to FastAPI, Uvicorn, NumPy, and pytest; the client uses React, ReactDOM, Vite, and Recharts.
