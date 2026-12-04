# Getting Started

## Install

```bash
git clone https://github.com/AgentCamp69/NeuralForge.git
cd NeuralForge
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

Verify the installation:

```bash
pytest
```

## Train a model from Python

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

`device="auto"` selects CUDA when it is available and CPU otherwise. Use
`device="cpu"` to force CPU execution.

### Watch progress from Python

```python
def on_epoch(epoch: int, values: dict) -> None:
    print(epoch, values)

trainer = Trainer(config=..., training_config=..., progress_callback=on_epoch)
```

### Cancel a run

```python
trainer.cancel()  # stops after the current batch
result = trainer.fit(dataset)
assert result.cancelled
```

## Launch the desktop GUI

```bash
neuralforge
```

The GUI provides eight tabs:

1. **Dashboard** — orientation and quick navigation.
2. **Dataset Manager** — load built-in datasets or a CSV, inspect split sizes.
3. **Model Editor** — set task, layer widths, and activations.
4. **Training** — epochs, batch size, learning rate, optimizer, loss, device,
   and seed, with live progress and a cancel button.
5. **Charts** — save loss/metric curves and architecture diagrams.
6. **Evaluation** — test metrics from the most recent run.
7. **Saved Models** — inspect and reload local checkpoints, and prune old ones.
8. **Experiment History** — compare runs recorded during training.

Training runs on a background thread, so the interface stays responsive. A
checkpoint is written to `.neuralforge/models/` in the working directory.

### Limit how many checkpoints are kept

The Saved Models tab has an **Automatic retention** limit. Set it to the number
of newest checkpoints you want to keep (0 turns it off); the oldest checkpoints
are then deleted after every training run. The limit is stored in the store
directory, so it survives a restart.

The same policy is available from Python:

```python
from neuralforge.storage import ModelStore

ModelStore().set_retention(20)
```

The manual **Prune Old Checkpoints** button performs a one-off cleanup instead.

## Reproducibility

`TrainingConfig.seed` seeds Python, NumPy, and PyTorch (including CUDA), and
is used for dataset splitting and batch shuffling. Re-running an example with
the same seed produces the same result on the same device.

## Device selection

```python
from neuralforge.core import resolve_device

resolve_device("auto")   # cuda if available, otherwise cpu
resolve_device("cpu")    # always cpu
resolve_device("cuda:0") # specific GPU; raises if unavailable
```
