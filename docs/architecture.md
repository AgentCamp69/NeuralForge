# Architecture

## Package layout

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

## Design decisions

### Production and educational code are separated

`neuralforge/layers` and `neuralforge/core` implement the production engine
with PyTorch. `neuralforge/educational` contains a second, self-contained
network written with NumPy only. The educational module never imports PyTorch,
which makes it safe to read alongside the production code as a reference
implementation.

### Configuration objects are plain dataclasses

`ModelConfig` and `TrainingConfig` are validated dataclasses. They serialize
directly with `dataclasses.asdict`, which keeps checkpoints and the experiment
log simple and human readable.

### Training is a single, explicit loop

`Trainer.fit` owns the epoch loop. It:

1. builds train/validation loaders from the dataset split;
2. runs a training pass and a validation pass per epoch;
3. records loss and the task metric (accuracy or R²) in `TrainingHistory`;
4. keeps the weights from the best validation loss;
5. evaluates the restored model on the test split;
6. writes a checkpoint.

Metrics are accumulated incrementally, so no per-epoch prediction copies are
retained.

### Cancellation is cooperative

`Trainer.cancel()` sets a flag that the loop checks before every batch. The run
finishes the current batch, stops, and returns a result marked
`cancelled=True` rather than raising. This keeps GUI shutdown and Ctrl-C
handling predictable.

### Device handling is automatic but explicit

`resolve_device` translates `"auto"`, `"cpu"`, `"cuda"`, and `"cuda:<index>"`
into a `torch.device`. `"auto"` never fails on a machine without an NVIDIA GPU.

### Storage is local and atomic

Checkpoints are written to `.neuralforge/models/` as a `.ckpt` tensor file plus
a `.json` metadata file. Metadata is written through a temporary file and
renamed, so an interrupted write cannot leave a half-written file. Weights are
loaded with `weights_only=True`, so loading a checkpoint never executes
arbitrary pickled code.

### Checkpoint retention is a stored policy, not a manual chore

Every training run writes a checkpoint, so the store grows without bound unless
something removes the old ones. `ModelStore.set_retention(keep)` writes the
limit into `settings.nforge` in the store directory; every later save then
trims the store back to that limit, whether the save came from the GUI or from
`Trainer.fit`. The policy lives next to the data it governs, so it survives a
restart and applies to every process that opens the store.

Pruning removes the checkpoint, its metadata sidecar, and the matching
experiment-history row together, so the history never points at a checkpoint
that no longer exists. Ordering is by the creation timestamp recorded in the
metadata, not by the file modification time, which is coarse and changes when a
checkpoint is copied.

### The GUI keeps training off the UI thread

`TrainingWorker` lives on a `QThread` and communicates with the widgets through
Qt signals. The UI thread never runs the training loop, so windows remain
interactive and the cancel button stays responsive.

## Data flow

```
CSV / built-in dataset
        │
        ▼
   DatasetBundle ──► split_dataset ──► normalize_dataset (fit on train only)
        │
        ▼
      Trainer.fit ──► TrainingHistory + EvaluationResult + Checkpoint
        │
        ├──► visualization (Matplotlib)
        ├──► storage (checkpoint + experiment log)
        └──► GUI (signals → progress, charts, evaluation tables)
```
