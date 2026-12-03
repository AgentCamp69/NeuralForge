# Educational NumPy Network

`neuralforge.educational` contains a second neural network implementation
written with NumPy only. It never imports PyTorch, which keeps it independent
from the production engine and makes it a readable reference for how
backpropagation works.

## What it implements

- A configurable stack of fully connected layers.
- ReLU, sigmoid, and tanh hidden activations.
- A softmax output for classification and a linear output for regression.
- Softmax cross-entropy loss for classification and mean squared error for
  regression.
- Mini-batch stochastic gradient descent with shuffling.
- Explicit forward and backward passes with no autodiff framework.

## Usage

```python
import numpy as np
from neuralforge.educational import NumPyFeedForwardNetwork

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
print(losses[0], losses[-1])
print(model.predict(x))
```

Run the complete example:

```bash
python examples/numpy_xor.py
```

## How the backward pass works

For each layer the network stores the activations from the forward pass. The
loss gradient is then propagated backwards:

1. The output gradient is computed from the loss (softmax cross-entropy
   simplifies to `probs - one_hot(y)`).
2. The weight gradient is `activation_in.T @ grad` and the bias gradient is
   `grad.sum(axis=0)`.
3. The gradient is carried to the previous layer through the current layer's
   weights and multiplied by the activation derivative.

Gradients are applied after every mini-batch, which is plain SGD.

## Differences from the production implementation

| | Educational | Production |
| --- | --- | --- |
| Backend | NumPy only | PyTorch |
| Location | `neuralforge.educational` | `neuralforge.core` / `neuralforge.layers` |
| Optimizers | SGD only | SGD and Adam |
| Validation, checkpoints, GUI | No | Yes |
| Purpose | Learning and reference | Real workloads |

Use `neuralforge.core.Trainer` for anything beyond experimentation.
