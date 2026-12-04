# HWIDOHOLY_STATE — NeuralForge

## Project

- **Name:** NeuralForge — local-first neural network workbench (PyTorch engine, PySide6 GUI).
- **Repository:** `/home/agent/NeuralForge`
- **Branch:** `main` (no remote pushes performed in this session).

## Current target

Stabilize the trainer contract and the Charts tab of the existing workbench.
No new feature scope was requested in this session; the work was the correction of
in-flight uncommitted changes and the regression coverage around them.

## Environment

| Item | Value |
|---|---|
| OS | CachyOS Linux, kernel 7.3.6-3-cachyos |
| Session | Wayland (`WAYLAND_DISPLAY=wayland-1`, `DISPLAY=:0`) |
| Python | 3.14.10 (`/home/agent/NeuralForge/.venv`) |
| PyTorch | 2.15.0+cu132 (CUDA 13.2, available) |
| GPU | NVIDIA GeForce RTX 4060, 7854 MiB VRAM |
| NumPy / matplotlib / PySide6 / scikit-learn | 2.5.5 / 3.11.2 / 6.12.1 / 1.9.1 |

## Architecture

- `neuralforge/core` — config, losses, training loop, runtime helpers.
- `neuralforge/layers` — `FeedForwardNetwork`.
- `neuralforge/data` — dataset loading, splitting, normalization.
- `neuralforge/metrics`, `neuralforge/optimizers`, `neuralforge/storage`.
- `neuralforge/visualization` — matplotlib helpers.
- `neuralforge/gui` — PySide6 workbench; `TrainingWorker` runs `Trainer.fit` on a `QThread`.

## Current milestone

Trainer argument handling and chart legend rendering verified; full suite green.

## Completed work

1. **Restored the trainer contract** (`neuralforge/core/training.py`).
   The working tree held an uncommitted change that set `self.model_config = config`
   unconditionally and dropped `.to(self.device)` for a supplied model.
   `TrainingWorker.run()` calls `Trainer(model=model, ...)` without `config=`
   (`neuralforge/gui/training_worker.py:40-46`), so that change raised
   `AttributeError: 'NoneType' object has no attribute 'task'` at `training.py:71`
   and would have left a caller-supplied model on the CPU while the data loader
   targeted CUDA. `docs/api.md:47-48` documents the intended contract
   ("an existing FeedForwardNetwork" / "ModelConfig when no model is supplied").
   Resolution: `self.model_config = config if model is None else model.config` and
   `self.model = (model if model is not None else FeedForwardNetwork(self.model_config)).to(self.device)`.
2. **Added an explicit diagnostic** — `Trainer` now raises
   `TypeError("model must be a FeedForwardNetwork instance; pass a ModelConfig through the 'config' argument instead")`
   when `model` is not a network (e.g. `Trainer(ModelConfig(...))` positionally).
3. **Regression coverage** — pre-built model without `config=`, CUDA placement of a
   caller-supplied model, and the invalid-model diagnostic.
4. **Fixed the chart legend regression** — the theme helper only styled an existing
   legend, so `axes.clear()` dropped the legend completely. It now creates it when missing.
   Verified by rendering the Charts tab offscreen from a real 12-epoch Iris run.

## Modified files and commits

| Commit | Change |
|---|---|
| `efa0fa8` | `fix(core): reject a non-network model argument with a clear type error` |
| `d9aba02` | `test(core): cover pre-built model training and CUDA device placement` |
| `c396fec` | `style(gui): make chart legends legible on the dark theme` |
| `a22f4a0` | `fix(gui): restore chart legends after the theme restyle` |

Files touched: `neuralforge/core/training.py`, `neuralforge/gui/widgets/charts_view.py`,
`tests/test_training.py`, `tests/test_cuda.py`, `tests/test_gui_startup.py`.
The working tree is clean at `a22f4a0`.

## Test results

- Full suite: `72 passed, 1 skipped in 6.29s` (`.venv/bin/python -m pytest -q`).
  The single skip is `tests/test_cuda.py::test_cuda_request_without_gpu_raises_clear_error`,
  which skips on CUDA-capable hosts by design.
- Before the trainer fix, the same suite stalled in `tests/test_gui_training.py` and left one
  failure (`F`) — that was the regression, not an infrastructure problem.
- CUDA path exercised: `test_cuda_training_runs_and_produces_metrics`,
  `test_cuda_model_parameters_stay_on_cuda`, `test_supplied_model_is_moved_to_cuda` all ran
  (CUDA is available on this host).

## Runtime checks

- Launched: `timeout 18 .venv/bin/neuralforge` on the live Wayland session — stayed alive for
  the full 18 s with no output on stdout/stderr (exit code 124 from `timeout`, no traceback).
- Smoke test through the public API on CUDA: iris, 20 epochs → accuracy 0.9333, not cancelled.
- Observed: offscreen render of the Charts tab (`/tmp/opencode/nf_charts_loss.png`,
  `/tmp/opencode/nf_charts_metric.png`) produced from a real training run — themed legend
  present, curves and axis labels legible.
- Temporary diagnostic script (not part of the repo): `/tmp/opencode/nf_chart_check.py`.

## Known problems

- None open. Two stale pytest processes from an earlier session were left hanging in the GUI
  training test; they were terminated (`SIGTERM`) after the cause was identified.

## Unresolved dependencies

- None for this milestone.

## Next executable task

- No task is queued. Candidate follow-ups, in order of value:
  1. Add a layout check so the chart canvases keep a usable size when the Charts tab is not
     the active tab (they fall back to 296x96 until the tab is laid out).
  2. Extend the storage layer with a retention policy for `.neuralforge/models`, which now
     accumulates one checkpoint pair per training run.
