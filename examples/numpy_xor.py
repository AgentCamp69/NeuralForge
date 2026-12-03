"""Solve the XOR problem with the educational NumPy network.

This example intentionally uses no PyTorch code — see
``neuralforge.educational`` for the from-scratch implementation.

Run with::

    python examples/numpy_xor.py
"""

from __future__ import annotations

import numpy as np

from neuralforge.educational import NumPyFeedForwardNetwork


def main() -> None:
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    y = np.array([0, 1, 1, 0], dtype=np.float64)

    model = NumPyFeedForwardNetwork.build(
        input_dim=2,
        hidden_dims=(8,),
        output_dim=2,
        activation="tanh",
        task="classification",
        seed=7,
        learning_rate=0.5,
    )
    losses = model.fit(x, y, epochs=400, batch_size=4, seed=7)

    predictions = model.predict(x)
    print(f"Initial loss: {losses[0]:.6f}")
    print(f"Final loss:   {losses[-1]:.6f}")
    for inputs, target, prediction in zip(x, y, predictions):
        print(f"  {inputs.tolist()} -> target {int(target)}, predicted {int(prediction)}")


if __name__ == "__main__":
    main()
