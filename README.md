# NeuralForge

NeuralForge is a local-first machine learning workbench with a PyTorch training engine, an independent NumPy neural network for learning, and a PySide6 desktop interface. It supports classification and regression without requiring a GPU or any online service.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest
neuralforge
```

CPU execution works by default. Set the training device to `auto` to use CUDA when PyTorch reports it is available.

## Project layout

- `neuralforge/core`: configuration, training, and evaluation
- `neuralforge/layers`: production PyTorch networks and activations
- `neuralforge/optimizers`: optimizer construction
- `neuralforge/data`: built-in/CSV datasets, splitting, and normalization
- `neuralforge/metrics`: classification and regression metrics
- `neuralforge/visualization`: history and network plots
- `neuralforge/storage`: safe checkpoints and experiment history
- `neuralforge/educational`: standalone NumPy implementation
- `neuralforge/gui`: desktop workbench
- `examples`, `tests`, `docs`: runnable examples, tests, and guides

See `docs/` for detailed usage as features are implemented.
