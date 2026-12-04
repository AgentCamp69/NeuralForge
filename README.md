# NeuralForge

NeuralForge is a local-first machine learning workbench: load datasets, design
neural networks, train them, evaluate the results, and keep every artifact on
your own machine. It ships a PyTorch training engine, a separate NumPy network
written from scratch for learning, and a PySide6 desktop application.

No accounts, API keys, paid services, or subscriptions are required. A GPU is
optional — CUDA is used automatically when available and everything runs on the
CPU otherwise.

## Features

- **Datasets** — Iris, Diabetes, and Two Moons built in; any header-bearing CSV
  with numeric features can be loaded.
- **Preprocessing** — deterministic train/validation/test splitting and
  standardization fitted on training data only.
- **Models** — configurable feedforward networks with ReLU, sigmoid, tanh, and
  softmax activations, for classification and regression.
- **Training** — SGD and Adam, mini-batches, validation tracking, reproducible
  seeds, cooperative cancellation, and best-checkpoint selection.
- **Losses** — cross-entropy and mean squared error.
- **Evaluation** — accuracy, macro precision/recall/F1, confusion matrix, MAE,
  MSE, RMSE, and R².
- **Visualization** — loss and metric history plots plus network architecture
  diagrams.
- **Storage** — atomic local checkpoints, an append-only experiment log, and a
  checkpoint retention policy that keeps the newest runs on disk.
- **Desktop GUI** — a polished dark-theme PySide6 workbench with live training
  progress that stays responsive while models train in a background thread.
- **Educational code** — a standalone NumPy network with explicit
  forward/backward passes, fully separated from the PyTorch engine.

## Installation

```bash
git clone https://github.com/AgentCamp69/NeuralForge.git
cd NeuralForge
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

Python 3.10 or newer is required.

## Quick start

```python
from neuralforge import ModelConfig, Trainer, TrainingConfig, load_builtin

dataset = load_builtin("iris", seed=42)

trainer = Trainer(
    config=ModelConfig(
        input_dim=dataset.input_dim,
        output_dim=dataset.output_dim,
        hidden_dims=(32, 16),
        activation="relu",
        task="classification",
    ),
    training_config=TrainingConfig(
        epochs=60,
        batch_size=16,
        learning_rate=0.01,
        optimizer="adam",
        device="auto",
        seed=42,
    ),
)

result = trainer.fit(dataset)
print(result.test_result.summary())
```

```
task: classification
samples: 30
loss: 0.298506
accuracy: 0.9333
precision_macro: 0.9444
recall_macro: 0.9333
f1_macro: 0.9327
```

## Desktop GUI

```bash
neuralforge
```

The GUI provides eight functional tabs: Dashboard, Dataset Manager, Model
Editor, Training, Charts, Evaluation, Saved Models, and Experiment History.
Training runs on a background thread, so the interface stays responsive and the
cancel button works during a run.

## Examples

```bash
python examples/train_classification.py   # Iris classification with PyTorch
python examples/train_regression.py       # Diabetes regression with PyTorch
python examples/numpy_xor.py              # XOR with the NumPy-only network
python examples/hyperparameter_sweep.py   # Compare architectures and hyperparameters
```

## Project layout

```
neuralforge/
├── core/           Configuration, losses, training loop, runtime helpers
├── layers/         PyTorch layers and the feedforward network
├── optimizers/     Optimizer factory (SGD, Adam)
├── data/           Dataset loading, splitting, normalization
├── metrics/        Classification and regression metrics
├── visualization/  Matplotlib history and network plots
├── storage/        Checkpoints and experiment history
├── educational/    Standalone NumPy network (no PyTorch)
└── gui/            PySide6 desktop workbench
```

## Tests

```bash
pytest
```

The suite covers dataset loading and normalization, forward passes for every
activation, training convergence, optimizer updates, model saving and loading,
CPU operation, metric correctness, visualization output, and GUI startup.

## Documentation

- [Getting started](docs/getting-started.md)
- [Architecture](docs/architecture.md)
- [API reference](docs/api.md)
- [Datasets](docs/datasets.md)
- [Educational NumPy network](docs/educational.md)

## License

MIT
