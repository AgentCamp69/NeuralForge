"""Compare several model architectures and hyperparameters on one dataset.

Run with::

    python examples/hyperparameter_sweep.py
"""

from __future__ import annotations

from dataclasses import asdict

from neuralforge import ModelConfig, Trainer, TrainingConfig, load_builtin
from neuralforge.storage import ExperimentRecord, ModelStore


def main() -> None:
    dataset = load_builtin("moons", seed=42, samples=400)
    store = ModelStore()

    experiments = [
        {"hidden_dims": (8,), "activation": "relu", "learning_rate": 0.01},
        {"hidden_dims": (16, 8), "activation": "relu", "learning_rate": 0.01},
        {"hidden_dims": (16, 8), "activation": "tanh", "learning_rate": 0.01},
        {"hidden_dims": (32,), "activation": "sigmoid", "learning_rate": 0.05},
    ]

    print(f"{'architecture':<28}{'activation':<12}{'lr':<8}{'accuracy':<10}{'f1'}")
    print("-" * 62)
    for experiment in experiments:
        model_config = ModelConfig(
            input_dim=dataset.input_dim,
            output_dim=dataset.output_dim,
            hidden_dims=experiment["hidden_dims"],
            activation=experiment["activation"],
            task="classification",
        )
        training_config = TrainingConfig(
            epochs=60,
            batch_size=32,
            learning_rate=experiment["learning_rate"],
            optimizer="adam",
            device="auto",
            seed=42,
        )
        trainer = Trainer(config=model_config, training_config=training_config)
        result = trainer.fit(dataset)
        metrics = result.test_result.summary()
        print(
            f"{str(experiment['hidden_dims']):<28}"
            f"{experiment['activation']:<12}"
            f"{experiment['learning_rate']:<8}"
            f"{metrics.get('accuracy', '—'):<10}"
            f"{metrics.get('f1_macro', '—')}"
        )
        store.record_experiment(
            ExperimentRecord(
                checkpoint_id=result.checkpoint_path.stem if result.checkpoint_path else "",
                dataset_name=dataset.name,
                model_config=asdict(model_config),
                training_config=asdict(training_config),
                metrics=metrics,
            )
        )

    print(f"\nExperiment history written to {store.history_path}")


if __name__ == "__main__":
    main()
