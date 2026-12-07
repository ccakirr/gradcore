import numpy as np

from gradcore import Tensor, cross_entropy


EPS = 1e-5
RTOL = 1e-4
ATOL = 1e-6


def numerical_gradient(fn, inputs, input_index):
    data = inputs[input_index]
    gradient = np.zeros_like(data, dtype=np.float64)

    for idx in np.ndindex(data.shape):
        plus = [x.copy() for x in inputs]
        minus = [x.copy() for x in inputs]

        plus[input_index][idx] += EPS
        minus[input_index][idx] -= EPS

        f_plus = fn(*[Tensor(x) for x in plus]).data.item()
        f_minus = fn(*[Tensor(x) for x in minus]).data.item()

        gradient[idx] = (f_plus - f_minus) / (2 * EPS)

    return gradient


def gradcheck(fn, *values):
    inputs = [
        np.array(value, dtype=np.float64)
        for value in values
    ]

    tensors = [
        Tensor(value, requires_grad=True)
        for value in inputs
    ]

    loss = fn(*tensors)

    assert loss.shape == ()

    loss.backward()

    for i, tensor in enumerate(tensors):
        expected = numerical_gradient(fn, inputs, i)

        assert tensor.grad is not None
        assert tensor.grad.shape == tensor.shape
        assert np.all(np.isfinite(tensor.grad))
        assert np.all(np.isfinite(expected))

        np.testing.assert_allclose(
            tensor.grad,
            expected,
            rtol=RTOL,
            atol=ATOL,
            err_msg=f"Gradient check failed for input {i}"
        )


# =========================
# Basic Operators
# =========================

def test_gradcheck_add():
    gradcheck(
        lambda a, b: (a + b).sum(),
        [1, 2, 3],
        [4, 5, 6]
    )


def test_gradcheck_mul():
    gradcheck(
        lambda a, b: (a * b).sum(),
        [1, -2, 3],
        [4, 5, -6]
    )


def test_gradcheck_matmul():
    gradcheck(
        lambda a, b: (
            (a @ b) * Tensor([[1, 2], [3, 4]])
        ).sum(),
        [[1, 2, 3], [4, 5, 6]],
        [[1, 2], [3, 4], [5, 6]]
    )


def test_gradcheck_sum():
    gradcheck(
        lambda a: a.sum(),
        [[1, 2], [3, 4]]
    )


def test_gradcheck_mean():
    gradcheck(
        lambda a: a.mean(),
        [[1, 2], [3, 4]]
    )


def test_gradcheck_transpose():
    gradcheck(
        lambda a: (
            a.transpose() *
            Tensor([[1, 2], [3, 4], [5, 6]])
        ).sum(),
        [[1, 2, 3], [4, 5, 6]]
    )


def test_gradcheck_exp():
    gradcheck(
        lambda a: a.exp().sum(),
        [-2, -1, 0, 1, 2]
    )


def test_gradcheck_log():
    gradcheck(
        lambda a: a.log().sum(),
        [0.2, 0.5, 1, 2, 5]
    )


def test_gradcheck_relu():
    gradcheck(
        lambda a: a.relu().sum(),
        [-3, -1, 0.5, 2, 4]
    )


# =========================
# Broadcasting
# =========================

def test_gradcheck_broadcast_add():
    gradcheck(
        lambda a, b: (a + b).sum(),
        [[1, 2], [3, 4], [5, 6]],
        [10, 20]
    )


def test_gradcheck_broadcast_mul():
    gradcheck(
        lambda a, b: (a * b).sum(),
        [[2], [4], [6]],
        [[10, 20]]
    )


def test_gradcheck_scalar_broadcast():
    gradcheck(
        lambda a, b: (a * b + b).sum(),
        [[1, 2], [3, 4]],
        2.5
    )


# =========================
# Computation Graph
# =========================

def test_gradcheck_shared_node():
    def fn(x):
        h = x * x
        return (h + h * h).sum()

    gradcheck(fn, [1, -2, 3])


# =========================
# Softmax
# =========================

def test_gradcheck_softmax():
    gradcheck(
        lambda a: (
            a.softmax() * Tensor([2, 3, 4])
        ).sum(),
        [2, 1, 0]
    )


def test_gradcheck_softmax_batch():
    gradcheck(
        lambda a: (
            a.softmax() *
            Tensor([[1, 2, 3], [4, 5, 6]])
        ).sum(),
        [[1, 2, 3], [4, 2, 1]]
    )


def test_gradcheck_softmax_axis():
    gradcheck(
        lambda a: (
            a.softmax(axis=0) *
            Tensor([[1, 2], [3, 4], [5, 6]])
        ).sum(),
        [[1, 2], [3, 4], [5, 6]]
    )


# =========================
# Cross Entropy
# =========================

def test_gradcheck_cross_entropy():
    gradcheck(
        lambda a: cross_entropy(a, [0, 2]),
        [[2, 1, 0], [1, 2, 4]]
    )


def test_gradcheck_cross_entropy_chain_rule():
    gradcheck(
        lambda a: cross_entropy(a, [1, 0]) * 3,
        [[2, 3, 1], [4, 2, 1]]
    )


# =========================
# Non-differentiable Points
# =========================

def test_relu_zero_gradient_convention():
    x = Tensor(0.0, requires_grad=True)

    x.relu().backward()

    assert x.grad == 0.0
