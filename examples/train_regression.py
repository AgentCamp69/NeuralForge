"""Train a regressor on the Diabetes dataset.

Run with::

    python examples/train_regression.py
"""

from __future__ import annotations

from neuralforge import ModelConfig, Trainer, TrainingConfig, load_builtin


def main() -> None:
    dataset = load_builtin("diabetes", seed=42)
    print(f"Loaded {dataset.name}: {dataset.sample_count} samples, {dataset.input_dim} features")

    trainer = Trainer(
        config=ModelConfig(
            input_dim=dataset.input_dim,
            output_dim=1,
            hidden_dims=(64, 32),
            activation="relu",
            task="regression",
        ),
        training_config=TrainingConfig(
            epochs=80,
            batch_size=32,
            learning_rate=0.005,
            optimizer="adam",
            device="auto",
            seed=42,
        ),
    )
    result = trainer.fit(dataset)

    print("\nTest metrics")
    for name, value in result.test_result.summary().items():
        print(f"  {name}: {value}")


if __name__ == "__main__":
    main()
