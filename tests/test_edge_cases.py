import numpy as np
import pytest

from gradcore import Tensor, Module, Linear, SGD


# =========================
# Autograd Edge Cases
# =========================

def test_repeated_backward():
    x = Tensor(2.0, requires_grad=True)
    h = x * x
    loss = h * 3

    loss.backward()
    assert x.grad == pytest.approx(12.0)

    loss.backward()
    assert x.grad == pytest.approx(24.0)


def test_backward_after_zero_grad():
    x = Tensor(2.0, requires_grad=True)
    h = x * x
    loss = h * 3

    loss.backward()
    x.zero_grad()
    loss.backward()

    assert x.grad == pytest.approx(12.0)


def test_backward_without_requires_grad():
    x = Tensor(2.0)

    with pytest.raises(RuntimeError):
        x.backward()


def test_empty_mean():
    x = Tensor([])

    with pytest.raises(ValueError):
        x.mean()


# =========================
# Numerical Stability
# =========================

@pytest.mark.parametrize("value", [
    np.nan,
    np.inf,
    -np.inf
])
def test_log_non_finite_input(value):
    with pytest.raises(ValueError):
        Tensor([value]).log()


# =========================
# Shared Parameters
# =========================

def test_shared_tensor_parameter():
    class SharedModule(Module):
        def __init__(self):
            self.weight = Tensor(2.0, requires_grad=True)
            self.shared_weight = self.weight

        def forward(self, x):
            return x * self.weight + x * self.shared_weight

    model = SharedModule()

    assert len(model.parameters()) == 1


def test_shared_submodule():
    class SharedModule(Module):
        def __init__(self):
            self.fc1 = Linear(2, 2)
            self.fc2 = self.fc1

        def forward(self, x):
            return self.fc2(self.fc1(x))

    model = SharedModule()

    assert len(model.parameters()) == 2


# =========================
# Optimizer Edge Cases
# =========================

@pytest.mark.parametrize("lr", [
    -0.1,
    0.0,
    np.nan,
    np.inf,
    -np.inf
])
def test_invalid_learning_rate(lr):
    w = Tensor(2.0, requires_grad=True)

    with pytest.raises(ValueError):
        SGD([w], lr=lr)


def test_optimizer_duplicate_parameter():
    w = Tensor(2.0, requires_grad=True)

    optimizer = SGD([w, w], lr=0.1)

    (w * w).backward()
    optimizer.step()

    assert w.data == pytest.approx(1.6)


def test_optimizer_invalid_parameter():
    with pytest.raises(TypeError):
        SGD([5, "invalid"])


# =========================
# Linear Edge Cases
# =========================

@pytest.mark.parametrize("in_features, out_features", [
    (0, 2),
    (2, 0),
    (-1, 2),
    (2, -1)
])
def test_linear_invalid_dimensions(in_features, out_features):
    with pytest.raises(ValueError):
        Linear(in_features, out_features)
