# NeuralForge Documentation

NeuralForge is a local-first machine learning workbench. It runs entirely on your
own machine: no accounts, no API keys, no paid services.

## Contents

| Guide | Purpose |
| --- | --- |
| [Getting started](getting-started.md) | Install, first training run, launch the GUI |
| [Architecture](architecture.md) | Package layout and design decisions |
| [API reference](api.md) | Public classes and functions |
| [Datasets](datasets.md) | Built-in datasets and the CSV format |
| [Educational NumPy network](educational.md) | A from-scratch network without PyTorch |

## Feature overview

- **Datasets** — Iris, Diabetes, and Two Moons ship with the framework; any
  header-bearing CSV with numeric features can be loaded.
- **Preprocessing** — deterministic train/validation/test splitting and
  standardization fitted on training data only.
- **Models** — configurable feedforward networks with ReLU, sigmoid, tanh, and
  softmax activations; classification and regression.
- **Training** — SGD and Adam, mini-batches, validation tracking, reproducible
  seeds, cancellation, and best-checkpoint selection.
- **Evaluation** — accuracy, macro precision/recall/F1, confusion matrix, MAE,
  MSE, RMSE, and R².
- **Visualization** — loss/metric history plots and network architecture diagrams.
- **Storage** — atomic local checkpoints, an append-only experiment log, and a
  checkpoint retention policy that keeps the newest runs on disk.
- **Desktop GUI** — a PySide6 workbench with live training progress that stays
  responsive while models train in a background thread.

## Requirements

- Python 3.10 or newer
- NumPy, PyTorch, Matplotlib, scikit-learn, PySide6
- A GPU is optional. CUDA is used automatically when PyTorch reports it is
  available; otherwise everything runs on the CPU.
