# API Reference

## Top-level package

```python
from neuralforge import (
    ModelConfig, TrainingConfig, Trainer, TrainingHistory, TrainingResult,
    DatasetBundle, load_builtin, load_csv, normalize_dataset, split_dataset,
    FeedForwardNetwork, evaluate_predictions, EvaluationResult,
    Checkpoint, ExperimentRecord, ModelStore, save_checkpoint, load_checkpoint,
    list_checkpoints,
)
```

## `neuralforge.core`

### `ModelConfig`

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `input_dim` | `int` | required | Number of input features |
| `output_dim` | `int` | required | Classes (≥2) or regression outputs (1) |
| `hidden_dims` | `tuple[int, ...]` | `(64, 32)` | Hidden layer widths |
| `activation` | `str` | `"relu"` | `relu`, `sigmoid`, `tanh`, `softmax` |
| `output_activation` | `str` | `"none"` | `none`, `sigmoid`, `softmax` |
| `task` | `str` | `"classification"` | or `regression` |

The `architecture` property returns the full width tuple, e.g. `(4, 64, 32, 3)`.

### `TrainingConfig`

| Field | Type | Default |
| --- | --- | --- |
| `epochs` | `int` | `100` |
| `batch_size` | `int` | `32` |
| `learning_rate` | `float` | `1e-3` |
| `optimizer` | `str` | `"adam"` (`adam`, `sgd`) |
| `loss` | `str \| None` | `None` (task default) |
| `weight_decay` | `float` | `0.0` |
| `device` | `str` | `"auto"` |
| `seed` | `int` | `42` |
| `shuffle` | `bool` | `True` |

### `Trainer`

```python
trainer = Trainer(
    model=None,              # or an existing FeedForwardNetwork
    config=None,             # ModelConfig when no model is supplied
    training_config=None,    # TrainingConfig
    device=None,             # overrides training_config.device
    progress_callback=None,  # callable(epoch: int, values: dict) -> None
)

result = trainer.fit(dataset)   # -> TrainingResult
trainer.cancel()                # cooperative cancellation
trainer.reset_cancel()          # clear the cancellation flag
trainer.evaluate_split(x, y)    # -> EvaluationResult
```

`TrainingResult` exposes `history`, `test_result`, `checkpoint_path`, and
`cancelled`.

### Runtime helpers

```python
from neuralforge.core import resolve_device, seed_everything
```

## `neuralforge.data`

```python
load_builtin(name, *, seed=42, normalize=True, samples=500) -> DatasetBundle
load_csv(path, target_column=-1, *, task="auto", seed=42, normalize=True) -> DatasetBundle
split_dataset(features, labels, *, task, name="Dataset", feature_names=None,
              class_names=None, validation_size=0.2, test_size=0.2, seed=42)
normalize_dataset(bundle, *, copy=False) -> DatasetBundle
```

`DatasetBundle` exposes `x_train/y_train`, `x_val/y_val`, `x_test/y_test`,
`task`, `name`, `feature_names`, `class_names`, `normalizer`, `input_dim`,
`output_dim`, `sample_count`, and `split(name)`.

`StandardNormalizer` provides `fit`, `transform(features, copy=True)`, and
`fit_transform`.

## `neuralforge.layers`

```python
from neuralforge.layers import FeedForwardNetwork, activation_layer

model = FeedForwardNetwork(ModelConfig(input_dim=4, output_dim=3))
output = model(torch.randn(8, 4))
model.architecture    # (4, 64, 32, 3)
model.parameter_count
```

## `neuralforge.optimizers`

```python
from neuralforge.optimizers import create_optimizer

optimizer = create_optimizer(model.parameters(), "adam", learning_rate=1e-3, weight_decay=0.0)
```

## `neuralforge.metrics`

```python
from neuralforge.metrics import evaluate_predictions

result = evaluate_predictions("classification", y_true, y_pred, loss=0.1, class_count=3)
result.summary()
```

## `neuralforge.visualization`

```python
from neuralforge.visualization import plot_history, plot_network, save_history_plot, save_network_plot

save_history_plot(history_snapshot, "history.png")
save_network_plot([4, 32, 16, 3], "network.png")
```

## `neuralforge.storage`

```python
from neuralforge.storage import (
    ModelStore, save_checkpoint, load_checkpoint, list_checkpoints, restore_model,
)

store = ModelStore()               # defaults to ./.neuralforge/models
store.save_checkpoint(checkpoint)
checkpoint = store.load_checkpoint(checkpoint_id)
store.record_experiment(ExperimentRecord(...))
store.experiment_history()
```

### Checkpoint retention

`ModelStore.set_retention(keep)` stores the number of newest checkpoints to keep
in the store directory (`settings.nforge`). The policy is persisted, so it
applies to every later save without further action — `Trainer.fit` honours it
too. `set_retention(None)` turns automatic pruning off.

```python
store = ModelStore()
store.set_retention(20)            # keep the newest 20 checkpoints
store.retention                    # -> 20

store.prune_checkpoints(keep=10)   # prune once, right now, -> removed ids
store.prune_checkpoints(keep=0)    # clear the store
```

`prune_checkpoints` deletes the oldest checkpoints beyond the limit together
with their metadata sidecars and their experiment-history rows, so the history
never points at a checkpoint that no longer exists.

`list_checkpoints(directory)` returns the checkpoint files of a store, newest
first. It does not create the directory.

```python
for path in list_checkpoints():
    print(path.stem, path.stat().st_mtime)
```

## `neuralforge.educational`

```python
from neuralforge.educational import NumPyFeedForwardNetwork

model = NumPyFeedForwardNetwork.build(
    input_dim=2, hidden_dims=(8,), output_dim=2,
    activation="tanh", task="classification", seed=7, learning_rate=0.5,
)
losses = model.fit(x, y, epochs=400, batch_size=4, seed=7)
predictions = model.predict(x)
```
