# GradCore

**A lightweight deep learning framework built from scratch with NumPy.**

GradCore is a lightweight deep learning framework featuring a custom reverse-mode automatic differentiation engine, differentiable tensor operations, neural network abstractions, loss functions, and optimization algorithms.

Built entirely from scratch using Python and NumPy, GradCore explores the mathematical and engineering foundations behind modern deep learning frameworks.

No PyTorch. No TensorFlow. No external autograd engine.

## Features

- Dynamic computation graph construction
- Reverse-mode automatic differentiation
- Gradient accumulation and explicit gradient reset
- Broadcasting-aware gradient propagation
- Topological backward traversal
- Numerically stable Softmax and Cross Entropy
- Stochastic Gradient Descent (SGD)
- Extensible neural network module abstraction
- Recursive parameter discovery and deduplication
- Linear layers and multi-layer perceptrons
- Mini-batch training powered by Trickle
- Command-line training interface
- Benchmark reporting and loss visualization
- Finite difference gradient validation

## Installation

Install GradCore from the repository:

```bash
pip install -e .
```

To enable training examples, benchmarking, and visualization:

```bash
pip install -e ".[training]"
```

For development and testing:

```bash
pip install -e ".[dev]"
```

## Quick Start

### Automatic Differentiation

```python
from gradcore import Tensor

x = Tensor(3.0, requires_grad=True)

y = x * x + 2 * x
y.backward()

print(y.data)  # 15.0
print(x.grad)  # 8.0
```

GradCore dynamically constructs the computation graph during the forward pass and propagates gradients through it during the backward pass.

### Training a Neural Network

```python
import numpy as np

from gradcore import Tensor, MLP, SGD, cross_entropy

np.random.seed(42)

X = Tensor([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 1, 1, 0])

model = MLP(2, 8, 2)
optimizer = SGD(model.parameters(), lr=0.03)

for epoch in range(10000):
    optimizer.zero_grad()

    logits = model(X)
    loss = cross_entropy(logits, y)

    loss.backward()
    optimizer.step()

predictions = np.argmax(model(X).data, axis=1)

print(predictions)
# [0 1 1 0]
```

The entire training process uses GradCore's own automatic differentiation and optimization mechanisms.

### Defining Custom Models

GradCore provides a `Module` abstraction inspired by modern deep learning frameworks.

```python
from gradcore import Module, Linear, Tensor


class NeuralNetwork(Module):
    def __init__(self):
        self.fc1 = Linear(2, 16)
        self.fc2 = Linear(16, 8)
        self.fc3 = Linear(8, 3)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x).relu()
        x = self.fc2(x).relu()

        return self.fc3(x)


model = NeuralNetwork()
parameters = model.parameters()
```

Trainable parameters are discovered recursively without manual registration. Shared parameters are deduplicated to prevent duplicate optimizer updates.

## Supported Operations

| Operation             | Forward | Backward |
| --------------------- | ------- | -------- |
| Addition              | ✓       | ✓        |
| Multiplication        | ✓       | ✓        |
| Matrix multiplication | ✓       | ✓        |
| Sum                   | ✓       | ✓        |
| Mean                  | ✓       | ✓        |
| Transpose             | ✓       | ✓        |
| Exponential           | ✓       | ✓        |
| Logarithm             | ✓       | ✓        |
| ReLU                  | ✓       | ✓        |
| Softmax               | ✓       | ✓        |
| Cross Entropy         | ✓       | ✓        |
| Broadcasting          | ✓       | ✓        |

All listed differentiable operations have been validated using finite difference gradient checks.

## Architecture

```text
                        GradCore
                            |
                    Neural Network API
                   Module / Linear / MLP
                            |
                  Loss Functions / SGD
                            |
                     Autograd Engine
               Graph / Backward / Gradients
                            |
                      Tensor Operations
                            |
                          NumPy
```

GradCore separates mathematical operations, automatic differentiation, neural network abstractions, optimization, and training utilities into independent components.

## Training CLI

Train a multiclass neural network directly from the terminal:

```bash
gradcore-train
```

Customize the training configuration:

```bash
gradcore-train \
    --epochs 100 \
    --lr 0.01 \
    --batch-size 32 \
    --hidden-size 16 \
    --seed 42
```

Available arguments:

| Argument        | Default | Description               |
| --------------- | ------: | ------------------------- |
| `--epochs`      |     100 | Number of training epochs |
| `--lr`          |    0.01 | Learning rate             |
| `--batch-size`  |      32 | Mini-batch size           |
| `--hidden-size` |      16 | Hidden layer dimension    |
| `--seed`        |      42 | Random seed               |

View available options:

```bash
gradcore-train --help
```

## Experimental Results

### XOR Classification

A two-layer neural network trained entirely using GradCore.

| Metric                         |    Result |
| ------------------------------ | --------: |
| Architecture                   | 2 → 8 → 2 |
| Trainable parameters           |        42 |
| Epochs                         |    10,000 |
| Learning rate                  |      0.03 |
| Accuracy                       |      100% |
| Mean correct-class probability |    99.84% |

Final predictions:

| Input  | Target | Prediction | Confidence |
| ------ | -----: | ---------: | ---------: |
| [0, 0] |      0 |          0 |     99.76% |
| [0, 1] |      1 |          1 |     99.84% |
| [1, 0] |      1 |          1 |     99.89% |
| [1, 1] |      0 |          0 |     99.88% |

### Multiclass Classification

A synthetic three-class classification experiment using a fixed random seed, independent training and test samples, and Trickle-powered mini-batch processing.

| Metric               |     Result |
| -------------------- | ---------: |
| Architecture         | 2 → 16 → 3 |
| Trainable parameters |         99 |
| Training samples     |        360 |
| Test samples         |        120 |
| Epochs               |        100 |
| Batch size           |         32 |
| Learning rate        |       0.01 |
| Random seed          |         42 |
| Training accuracy    |     99.72% |
| Test accuracy        |     98.33% |
| Majority baseline    |     33.33% |
| Initial epoch loss   |   3.042877 |
| Final epoch loss     |   0.015419 |
| Loss reduction       |     99.49% |

GradCore exceeded the majority-class baseline by 65 percentage points on held-out synthetic data.

### Training Loss



## Performance Benchmark

Recorded during the multiclass classification experiment on a macOS ARM64 environment.

| Metric              |              Result |
| ------------------- | ------------------: |
| Total training time |             63.5 ms |
| Average epoch time  |            0.635 ms |
| Processed samples   |              36,000 |
| Throughput          | 566,524 samples/sec |
| Optimizer steps     |               1,200 |

These measurements represent a single run on a small synthetic dataset. They are not intended as a performance comparison against production deep learning frameworks.

Training generates the following benchmark artifacts:

```text
benchmarks/
├── results.json
├── loss_history.csv
└── loss_curve.png
```

## Mathematical Foundations

### Reverse-Mode Automatic Differentiation

GradCore records differentiable operations in a dynamic computation graph and traverses the graph in reverse topological order.

Gradients from multiple computational paths are accumulated according to the chain rule.

### Broadcasting

Broadcasted gradients are reduced to the original operand shapes before accumulation, preserving the relationship between input parameters and output gradients.

### Numerical Stability

Softmax subtracts the maximum logit before exponentiation to prevent exponential overflow.

Cross Entropy operates directly on logits using a stable LogSumExp formulation, avoiding the numerical instability associated with taking the logarithm of underflowed probabilities.

### Gradient Validation

Analytical gradients are independently validated using central finite differences:

```text
f'(x) ≈ (f(x + ε) - f(x - ε)) / (2ε)
```

Validation configuration:

| Parameter           |   Value |
| ------------------- | ------: |
| Numerical precision | float64 |
| Epsilon             |    1e-5 |
| Relative tolerance  |    1e-4 |
| Absolute tolerance  |    1e-6 |

Non-differentiable points, such as ReLU at zero, are tested separately.

## Testing

GradCore includes an extensive automated test suite covering tensor operations, automatic differentiation, numerical stability, neural network modules, optimization, and edge cases.

```bash
python -m pytest --cov=gradcore --cov-report=term-missing
```

Latest verified core test results:

```text
181 passed
0 failed
99% statement coverage
```

Test categories:

- Tensor initialization and properties
- Forward and backward operations
- Broadcasting and gradient accumulation
- Finite difference gradient checks
- Loss functions
- Neural network modules
- Optimizer behavior
- Numerical stability
- Shared parameters
- Repeated backward execution
- Invalid inputs and dimensions

## Project Structure

```text
gradcore/
├── src/
│   ├── gradcore/
│   │   ├── __init__.py
│   │   ├── tensor.py
│   │   ├── nn.py
│   │   ├── losses.py
│   │   ├── optim.py
│   │   ├── training.py
│   │   └── cli.py
│   └── examples/
│       ├── train_xor.py
│       └── train_multiclass.py
├── tests/
│   ├── test_tensor.py
│   ├── test_operators.py
│   ├── test_autograd.py
│   ├── test_gradcheck.py
│   ├── test_losses.py
│   ├── test_nn.py
│   ├── test_optim.py
│   └── test_edge_cases.py
├── benchmarks/
├── pyproject.toml
└── README.md
```

## Dependencies

**Core**

- Python
- NumPy

**Training and visualization**

- Trickle (`tricklepy`)
- Matplotlib

**Development**

- pytest
- pytest-cov

Trickle provides the mini-batch processing infrastructure used in GradCore's multiclass training pipeline.

## Known Limitations

GradCore is an educational and experimental framework rather than a production-ready replacement for established deep learning libraries.

Current limitations include:

- CPU-only execution
- Float64 tensor representation
- Matrix multiplication limited to two-dimensional tensors
- Sum and mean reductions over the entire tensor
- Mean reduction for Cross Entropy
- No higher-order differentiation
- No automatic parameter discovery inside lists or dictionaries
- No protection against tensor mutation between forward and backward execution
- Limited handling of non-finite values across general tensor operations
- No distributed or mixed-precision training

For non-scalar outputs, calling `backward()` implicitly seeds the output gradient with ones.
