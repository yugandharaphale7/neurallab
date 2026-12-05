# NeuralLab

NeuralLab is an interactive neural-network playground for seeing how a small model learns instead of treating the model as a black box. Configure a dataset and hidden layers, run real NumPy training, and inspect the values emitted by each neuron and connection.

## Streamlit-only application

The deployable application is `streamlit_app.py`. It reuses the framework-free NumPy engine in `backend/engine.py` and deterministic datasets in `backend/datasets.py`; no separate FastAPI service or JavaScript build is required to run the playground.

The Streamlit interface includes:

- AND, OR, XOR, concentric-circle, two-arm spiral, and linear-regression datasets.
- Configurable hidden layers, neurons, activation functions, learning rate, epochs, batch size, and random seed.
- Real forward propagation, backpropagation, SGD updates, snapshots, selected-sample values, and training history.
- Monochrome SVG network visualization with positive/negative weight styling.
- Neuron and connection inspectors with optimizer before/gradient/after values.
- Numerical gradient checking using the existing engine implementation.

The original React/FastAPI implementation remains in the repository for reference and regression tests, but Streamlit is the only runtime needed for deployment.

## Requirements

- Python 3.11+
- `pip`

Install the dependencies:

```bash
python3 -m pip install -r requirements.txt
```

For the optional legacy FastAPI API and its regression tests, install the additional development dependencies:

```bash
python3 -m pip install -r requirements-dev.txt
```

## Run locally

From the project root:

```bash
streamlit run streamlit_app.py
```

Then open the local URL shown by Streamlit, normally `http://localhost:8501`.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Choose **Deploy an app**.
4. Select repository `yugandharaphale7/neurallab` and branch `main`.
5. Set **Main file path** to `streamlit_app.py`.
6. Click **Deploy**.

Streamlit Cloud automatically installs `requirements.txt`. No environment variables or database are required.

## Validate

Run the existing engine/API tests from the repository root:

```bash
python3 -m pip install -r requirements-dev.txt
python3 -m pytest -q
```

Compile-check the Streamlit app:

```bash
python3 -m py_compile streamlit_app.py
```

The old API can still be run for regression checks with:

```bash
uvicorn backend.app:app --reload --host 0.0.0.0 --port 8000
```

## Architecture

`streamlit_app.py` owns the Streamlit presentation and per-session UI state. `backend/engine.py` contains the neural-network math. `backend/datasets.py` generates deterministic datasets. `backend/app.py` remains the original FastAPI compatibility surface and is not required by the Streamlit deployment.
