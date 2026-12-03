"""Train a classifier on the Iris dataset and report test metrics.

Run with::

    python examples/train_classification.py
"""

from __future__ import annotations

from neuralforge import ModelConfig, Trainer, TrainingConfig, load_builtin


def main() -> None:
    dataset = load_builtin("iris", seed=42)
    print(
        f"Loaded {dataset.name}: {dataset.sample_count} samples, "
        f"{dataset.input_dim} features, {dataset.output_dim} classes"
    )

    model_config = ModelConfig(
        input_dim=dataset.input_dim,
        output_dim=dataset.output_dim,
        hidden_dims=(32, 16),
        activation="relu",
        task="classification",
    )
    training_config = TrainingConfig(
        epochs=60,
        batch_size=16,
        learning_rate=0.01,
        optimizer="adam",
        device="auto",
        seed=42,
    )

    trainer = Trainer(config=model_config, training_config=training_config)
    result = trainer.fit(dataset)

    print("\nFinal validation metrics")
    for name, value in result.test_result.summary().items():
        print(f"  {name}: {value}")
    print(f"\nBest checkpoint: {result.checkpoint_path}")


if __name__ == "__main__":
    main()
