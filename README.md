# GradCore

Differentiable tensor mathematics and neural network training for Python.

[![PyPI](https://img.shields.io/pypi/v/gradcore)](https://pypi.org/project/gradcore/)
![Python](https://img.shields.io/pypi/pyversions/gradcore)
![Backend](https://img.shields.io/badge/Backend-NumPy-013243)
![Tests](https://img.shields.io/badge/Tests-181%20Passed-brightgreen)
![Core Coverage](https://img.shields.io/badge/Core%20Coverage-99%25-brightgreen)
![Downloads](https://img.shields.io/pypi/dm/gradcore)

Build, differentiate, and train neural networks using a custom automatic differentiation engine.

Python and NumPy. Dynamic computation graphs. No external autograd engine.

## Overview

GradCore is a lightweight deep learning library built around a custom reverse-mode automatic differentiation engine.

It provides differentiable tensor operations, dynamic computation graphs, broadcasting-aware gradient propagation, neural network abstractions, numerically stable loss functions, and optimization mechanisms.

GradCore is designed for developers and researchers exploring the mathematical and engineering foundations of deep learning systems without relying on existing automatic differentiation frameworks.

## Features

- **Automatic Differentiation** — Compute gradients through dynamic computation graphs.
- **Tensor Mathematics** — Perform differentiable mathematical operations using NumPy.
- **Broadcasting** — Automatically reduce gradients to their original operand shapes.
- **Gradient Accumulation** — Accumulate gradients across shared computational paths.
- **Numerical Stability** — Stable Softmax and Cross Entropy implementations.
- **Neural Networks** — Build models using composable modules and linear layers.
- **Parameter Discovery** — Recursively discover and deduplicate trainable parameters.
- **Optimization** — Train models using Stochastic Gradient Descent.
- **Mini-Batch Training** — Integrate batch transformations through Trickle.
- **CLI** — Configure and train neural networks directly from the terminal.
- **Benchmarking** — Generate performance metrics, raw training data, and loss curves.
- **Gradient Validation** — Verify analytical gradients using finite differences.

## Installation

Install from PyPI:

```bash
pip install gradcore
```

For training and visualization:

```bash
pip install "gradcore[training]"
```

Install from source:

```bash
git clone https://github.com/ccakirr/gradcore.git
cd gradcore
pip install .
```

For development:

```bash
pip install -e ".[dev,training]"
```

To reproduce the development environment using the recorded dependency versions:

```bash
pip install -r requirements.lock
pip install -e . --no-deps
```

The dependency lock reflects the original development environment. Compatibility across different Python versions and operating systems may vary.

The distribution name and Python import name are both `gradcore`. The training command is `gradcore-train`.

## Quick Start

### Automatic Differentiation

```python
from gradcore import Tensor

x = Tensor(3.0, requires_grad=True)

y = x * x + x + x
y.backward()

print(y.data)
print(x.grad)
```

Output:

```text
15.0
8.0
```

GradCore constructs the computation graph during the forward pass and propagates gradients through it during the backward pass.

### Tensor Broadcasting

```python
from gradcore import Tensor

a = Tensor([
    [1, 2],
    [3, 4]
], requires_grad=True)

b = Tensor([10, 20], requires_grad=True)

result = (a + b).sum()
result.backward()

print(a.grad)
print(b.grad)
```

Output:

```text
[[1. 1.]
 [1. 1.]]

[2. 2.]
```

Broadcasted gradients are automatically reduced to the original operand shapes.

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
```

Output:

```text
[0 1 1 0]
```

The model learns the nonlinear XOR relationship entirely through GradCore's differentiation and optimization mechanisms.

### Custom Neural Networks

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

Trainable parameters are discovered recursively through nested modules.

Shared parameters are deduplicated to prevent duplicate optimizer updates.

## Architecture

```mermaid
flowchart TD
    A[Training API / CLI] --> B[Trickle Batch Pipeline]
    B --> C[Neural Network]
    C --> D[Forward Pass]
    D --> E[Loss Function]
    E --> F[Backward Pass]
    F --> G[Parameter Gradients]
    G --> H[SGD Optimizer]
    H --> C

    D --> I[Tensor Operations]
    F --> J[Automatic Differentiation Engine]
    J --> K[Computation Graph]
    K --> I
    I --> L[NumPy]
```

GradCore separates tensor mathematics, gradient computation, neural network abstractions, optimization, and training orchestration.

NumPy provides numerical array operations. Gradient computation and propagation are implemented independently within GradCore.

## Tensor API

### Supported Operations

| Operation | Description | Differentiable |
|---|---|---|
| Addition | Element-wise addition | Yes |
| Multiplication | Element-wise multiplication | Yes |
| Matrix Multiplication | Two-dimensional matrix products | Yes |
| Sum | Sum of tensor elements | Yes |
| Mean | Mean of tensor elements | Yes |
| Transpose | Transpose tensor dimensions | Yes |
| Exp | Element-wise exponential | Yes |
| Log | Element-wise natural logarithm | Yes |
| ReLU | Rectified linear activation | Yes |
| Softmax | Normalized exponential probabilities | Yes |

### Tensor Properties

| Property | Description |
|---|---|
| `data` | Underlying NumPy array |
| `grad` | Accumulated gradient |
| `shape` | Tensor dimensions |
| `dtype` | Numerical data type |
| `size` | Number of elements |
| `requires_grad` | Whether gradient computation is enabled |

### Gradient Management

| Method | Description |
|---|---|
| `backward()` | Propagates gradients through the computation graph |
| `zero_grad()` | Resets accumulated gradients |

For non-scalar outputs, calling `backward()` implicitly initializes the output gradient with ones.

Gradients accumulate across repeated backward executions at leaf tensors unless explicitly reset.

## Neural Network API

| Component | Description |
|---|---|
| `Module` | Base abstraction for neural network modules |
| `Linear` | Fully connected affine transformation |
| `MLP` | Two-layer multilayer perceptron with ReLU activation |
| `SGD` | Stochastic Gradient Descent optimizer |
| `cross_entropy` | Numerically stable classification loss |

### Linear Layers

```python
from gradcore import Tensor, Linear

layer = Linear(3, 2)

x = Tensor([
    [1.0, 2.0, 3.0]
])

output = layer(x)

print(output.shape)
```

Output:

```text
(1, 2)
```

Linear layers initialize trainable weights using He initialization and biases with zeros.

### Optimization

GradCore exposes an explicit optimization cycle:

```python
optimizer.zero_grad()

logits = model(X)
loss = cross_entropy(logits, y)

loss.backward()
optimizer.step()
```

Gradient computation and parameter updates remain separate operations.

### Softmax

```python
from gradcore import Tensor

logits = Tensor([
    [2.0, 1.0, 0.1]
])

probabilities = logits.softmax()

print(probabilities.data)
```

Softmax supports axis selection and uses maximum subtraction to improve numerical stability.

### Cross Entropy

Cross Entropy accepts raw logits and integer class labels.

```python
import numpy as np

from gradcore import Tensor, cross_entropy

logits = Tensor([
    [2.0, 1.0, 0.1],
    [0.1, 1.0, 2.0]
], requires_grad=True)

targets = np.array([0, 2])

loss = cross_entropy(logits, targets)
loss.backward()

print(loss.data)
print(logits.grad)
```

The loss uses mean reduction across samples and a numerically stable LogSumExp formulation.

Cross Entropy validates input dimensions, target indices, and non-finite logits.

## Trickle Integration

GradCore integrates [Trickle](https://github.com/ccakirr/trickle) for mini-batch processing.

```python
from trickle.pipeline import Pipeline
from trickle.transforms import Batch

pipeline = Pipeline([
    Batch(batch_size=32)
])

for batch in pipeline.transform(range(100)):
    print(batch)
```

The training pipeline uses shuffled sample indices and Trickle transformations to construct mini-batches, including incomplete final batches.

Trickle is an optional training dependency and is not required by the automatic differentiation engine.

## CLI

GradCore provides a command-line interface for training a multiclass neural network.

Install the training dependencies:

```bash
pip install "gradcore[training]"
```

Run with the default configuration:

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

### Arguments

| Argument | Description | Default |
|---|---|---:|
| `--epochs` | Number of training epochs | 100 |
| `--lr` | Learning rate | 0.01 |
| `--batch-size` | Samples per mini-batch | 32 |
| `--hidden-size` | Hidden layer dimension | 16 |
| `--seed` | Random seed | 42 |
| `--help` | Display usage information | — |

Example output:

```text
Epoch   1/100 | Loss: 3.042877
Epoch  10/100 | Loss: 0.092148
Epoch  20/100 | Loss: 0.048951
Epoch  30/100 | Loss: 0.035541
Epoch  40/100 | Loss: 0.028761
Epoch  50/100 | Loss: 0.024509
Epoch  60/100 | Loss: 0.021593
Epoch  70/100 | Loss: 0.019432
Epoch  80/100 | Loss: 0.017795
Epoch  90/100 | Loss: 0.016510
Epoch 100/100 | Loss: 0.015419

--- Training Results ---
Train accuracy: 99.72%
Test accuracy: 98.33%
Majority baseline: 33.33%
Initial epoch loss: 3.042877
Final epoch loss: 0.015419

--- Benchmark Results ---
Training time: 0.0639 seconds
Time per epoch: 0.000639 seconds
Samples processed: 36000
Samples per second: 563447.52
Parameter count: 99
Optimizer steps: 1200
```

Training results are saved automatically to the `benchmarks/` directory within the current working directory.

## Mathematical Foundations

### Reverse-Mode Automatic Differentiation

GradCore represents differentiable operations as a directed acyclic computation graph.

Each operation stores its parent tensors and a local backward function. During backward execution, graph nodes are visited in reverse topological order.

Gradients are propagated according to the chain rule and accumulated when multiple computational paths contribute to the same tensor.

### Broadcasting

When operands have different but compatible shapes, NumPy broadcasts their values during forward execution.

During backward execution, GradCore reduces the resulting gradients across broadcasted dimensions to recover each operand's original shape.

### Numerical Stability

Softmax subtracts the maximum logit before exponentiation to avoid exponential overflow for finite logits.

Cross Entropy operates directly on logits using a stable LogSumExp formulation rather than computing the logarithm of potentially underflowed probabilities.

These mechanisms improve stability without changing the underlying mathematical objective.

### Gradient Validation

Analytical gradients are independently verified using central finite differences:

```text
f'(x) ≈ (f(x + ε) - f(x - ε)) / (2ε)
```

| Configuration | Value |
|---|---:|
| Numerical precision | float64 |
| Epsilon | 1e-5 |
| Relative tolerance | 1e-4 |
| Absolute tolerance | 1e-6 |

Gradient validation covers differentiable tensor operations, broadcasting, shared computational paths, Softmax, and Cross Entropy.

Non-differentiable points, including ReLU at zero, are evaluated separately.

## Experimental Results

### XOR Classification

A two-layer neural network trained entirely using GradCore.

| Metric | Result |
|---|---:|
| Architecture | 2 → 8 → 2 |
| Trainable parameters | 42 |
| Epochs | 10,000 |
| Learning rate | 0.03 |
| Random seed | 42 |
| Training accuracy | 100% |
| Mean correct-class probability | 99.84% |

Final predictions:

| Input | Target | Prediction | Confidence |
|---|---:|---:|---:|
| [0, 0] | 0 | 0 | 99.76% |
| [0, 1] | 1 | 1 | 99.84% |
| [1, 0] | 1 | 1 | 99.89% |
| [1, 1] | 0 | 0 | 99.88% |

The XOR experiment demonstrates that GradCore can train a nonlinear neural network through its own gradient engine.

### Multiclass Classification

A synthetic three-class classification experiment using a fixed random seed, separate training and test samples, and Trickle-powered mini-batch processing.

| Metric | Result |
|---|---:|
| Architecture | 2 → 16 → 3 |
| Trainable parameters | 99 |
| Classes | 3 |
| Training samples | 360 |
| Held-out test samples | 120 |
| Epochs | 100 |
| Batch size | 32 |
| Learning rate | 0.01 |
| Random seed | 42 |
| Training accuracy | 99.72% |
| Test accuracy | 98.33% |
| Majority baseline | 33.33% |
| Initial epoch loss | 3.042877 |
| Final epoch loss | 0.015419 |
| Loss reduction | 99.49% |

### Learning Characteristics

The multiclass experiment resulted in:

- 99.49% reduction in recorded epoch loss.
- 65 percentage points improvement over the majority-class baseline.
- 359 correct predictions across 360 training samples.
- 118 correct predictions across 120 held-out test samples.
- Consistent training results under repeated execution with the same seed and configuration in the development environment.

These results demonstrate successful learning and generalization on a controlled synthetic classification task.

They are not intended to represent performance on complex real-world datasets.

### Training Loss

![Multiclass Training Loss](benchmarks/loss_curve.png)

## Performance

Benchmarks were executed on Apple Silicon (ARM64).

| Metric | Result |
|---|---:|
| Total training time | 63.9 ms |
| Average epoch time | 0.639 ms |
| Processed samples | 36,000 |
| Throughput | 563,448 samples/sec |
| Optimizer steps | 1,200 |
| Trainable parameters | 99 |

### Benchmark Methodology

- Deterministic synthetic Gaussian classification dataset.
- Three balanced classes.
- Separate training and held-out test samples.
- Fixed random seed of 42.
- Two-layer MLP with 16 hidden units.
- Batch size of 32.
- SGD with a learning rate of 0.01.
- Sample-weighted epoch loss aggregation.
- High-resolution timing using `time.perf_counter()`.
- Explicit processed sample and optimizer step counters.

The benchmark measures the complete training loop, including batch processing, forward execution, loss computation, backward execution, parameter updates, and progress logging.

Dataset generation, model initialization, evaluation, result serialization, and visualization are excluded from the recorded training time.

The recorded epoch loss represents the sample-weighted average of mini-batch losses during each epoch.

These measurements represent a single benchmark execution and may vary depending on hardware, Python version, NumPy configuration, and system load.

They are not intended as a performance comparison against production deep learning frameworks.

### Reproduce

```bash
pip install "gradcore[training]"
```

```bash
gradcore-train \
    --epochs 100 \
    --lr 0.01 \
    --batch-size 32 \
    --hidden-size 16 \
    --seed 42
```

Alternatively, run the examples directly from the repository:

```bash
python src/examples/train_xor.py
python src/examples/train_multiclass.py
```

### Benchmark Artifacts

```text
benchmarks/
├── results.json
├── loss_history.csv
└── loss_curve.png
```

| Artifact | Description |
|---|---|
| [results.json](benchmarks/results.json) | Training configuration, evaluation metrics, and performance measurements |
| [loss_history.csv](benchmarks/loss_history.csv) | Raw epoch-level loss history |
| [loss_curve.png](benchmarks/loss_curve.png) | Training loss visualization |

The datasets used in the experiments are generated programmatically. No external dataset is required.

## Testing

GradCore's core implementation has 181 passing automated tests and approximately 99% statement coverage.

```bash
python -m pytest -v
```

Run coverage analysis:

```bash
python -m pytest \
    --cov=gradcore \
    --cov-report=term-missing
```

### Test Coverage

| Component | Validation |
|---|---|
| Tensor | Initialization, properties, and data representation |
| Operators | Forward and backward correctness |
| Autograd | Topological traversal and gradient accumulation |
| Broadcasting | Shape-aware gradient reduction |
| Gradient Checks | Finite difference validation |
| Loss Functions | Classification correctness and numerical stability |
| Neural Networks | Module composition and parameter discovery |
| Optimization | Gradient reset and parameter updates |
| Edge Cases | Invalid inputs and repeated backward execution |

The test suite covers mathematical correctness, numerical stability, and framework behavior.

### Gradient Check Results

| Metric | Result |
|---|---:|
| Smooth gradient checks | 18/18 passed |
| ReLU boundary convention | Passed |
| Total gradient validation tests | 19/19 passed |

Run gradient validation independently:

```bash
python -m pytest tests/test_gradcheck.py -v
```

### Verified Core Results

```text
181 passed
0 failed
99% statement coverage
```

The reported coverage refers to the core implementation before the addition of the training and CLI modules. The CLI has also been validated through a successful end-to-end multiclass training execution.

## Project Structure

```text
gradcore/
├── benchmarks/
│   ├── results.json
│   ├── loss_history.csv
│   └── loss_curve.png
├── src/
│   ├── gradcore/
│   │   ├── __init__.py
│   │   ├── cli.py
│   │   ├── losses.py
│   │   ├── nn.py
│   │   ├── optim.py
│   │   ├── tensor.py
│   │   └── training.py
│   └── examples/
│       ├── train_multiclass.py
│       └── train_xor.py
├── tests/
│   ├── test_autograd.py
│   ├── test_edge_cases.py
│   ├── test_gradcheck.py
│   ├── test_losses.py
│   ├── test_nn.py
│   ├── test_operators.py
│   ├── test_optim.py
│   └── test_tensor.py
├── LICENSE
├── README.md
├── pyproject.toml
└── requirements.lock
```

## Dependencies

### Core

- NumPy

### Training and Visualization

- Trickle (`tricklepy`)
- Matplotlib

### Development and Distribution

- pytest
- pytest-cov
- build
- twine

The core implementation does not depend on PyTorch, TensorFlow, JAX, or any external automatic differentiation framework.

Training and visualization dependencies are optional and remain independent of the core runtime.

## Design Principles

- **First Principles** — Implement differentiation mechanisms rather than delegate them to external frameworks.
- **Mathematical Correctness** — Validate analytical gradients against numerical approximations.
- **Explicit Control** — Keep gradient computation and optimization visible to the developer.
- **Composition Over Complexity** — Build neural networks through independent, reusable modules.
- **Numerical Stability** — Avoid preventable overflow and underflow in classification operations.
- **Minimal Dependencies** — Keep the core runtime independent of training and visualization utilities.
- **Reproducibility** — Use deterministic experiments and preserve raw benchmark results.
- **Separation of Concerns** — Keep mathematical operations, model abstractions, optimization, and orchestration independent.

## Known Limitations

- Execution is CPU-only.
- Tensor representation uses float64.
- Matrix multiplication supports two-dimensional tensors.
- Sum and mean reduce over the entire tensor.
- Cross Entropy supports mean reduction and integer class labels.
- Higher-order differentiation is not supported.
- SGD is the only implemented optimizer.
- Parameter discovery does not traverse lists or dictionaries.
- Computation graph traversal is recursive.
- Tensor mutation between forward and backward execution is unsupported.
- General mathematical operations may propagate non-finite values according to NumPy behavior.
- Distributed training and mixed-precision execution are not supported.
- Existing benchmark files are overwritten when training is repeated.

GradCore is an educational and experimental deep learning library, not a production-ready replacement for established frameworks.

## Contributing

Issues, suggestions, and pull requests are welcome.

Before submitting changes, install the development dependencies and run the test suite:

```bash
pip install -e ".[dev,training]"
python -m pytest
```

New differentiable operations should include forward correctness tests, backward correctness tests, and finite difference gradient validation.

## License

See the [LICENSE](LICENSE) file for licensing information.

## Author

**[Caner Çakır](https://www.ccakir.com.tr)**

[GitHub](https://github.com/ccakirr) · [PyPI](https://pypi.org/project/gradcore/)

---

**GradCore — Deep learning from first principles.**