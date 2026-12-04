"""NeuralForge: local-first neural network training and experimentation.

Quick start::

    from neuralforge import Trainer, ModelConfig, TrainingConfig, load_builtin

    data = load_builtin("iris")
    trainer = Trainer(
        config=ModelConfig(input_dim=data.input_dim, output_dim=data.output_dim),
        training_config=TrainingConfig(epochs=50),
    )
    result = trainer.fit(data)
    print(result.test_result.summary())
"""

from neuralforge.core import ModelConfig, TrainingConfig, Trainer, TrainingHistory, TrainingResult
from neuralforge.data import DatasetBundle, load_builtin, load_csv, normalize_dataset, split_dataset
from neuralforge.layers import FeedForwardNetwork
from neuralforge.metrics import EvaluationResult, evaluate_predictions
from neuralforge.storage import (
    Checkpoint,
    ExperimentRecord,
    ModelStore,
    list_checkpoints,
    load_checkpoint,
    save_checkpoint,
)

__version__ = "0.1.0"

__all__ = [
    "Checkpoint",
    "DatasetBundle",
    "EvaluationResult",
    "ExperimentRecord",
    "FeedForwardNetwork",
    "ModelConfig",
    "ModelStore",
    "Trainer",
    "TrainingConfig",
    "TrainingHistory",
    "TrainingResult",
    "__version__",
    "evaluate_predictions",
    "list_checkpoints",
    "load_builtin",
    "load_checkpoint",
    "load_csv",
    "normalize_dataset",
    "save_checkpoint",
    "split_dataset",
]
