import operator
import numpy as np
import pytest

from gradcore import Tensor


def test_add_backward():
    a = Tensor(3, requires_grad=True)
    b = Tensor(4, requires_grad=True)

    c = a + b
    c.backward()

    np.testing.assert_allclose(a.grad, 1.0)
    np.testing.assert_allclose(b.grad, 1.0)
    np.testing.assert_allclose(c.grad, 1.0)


def test_mul_backward():
    a = Tensor(3, requires_grad=True)
    b = Tensor(4, requires_grad=True)

    c = a * b
    c.backward()

    np.testing.assert_allclose(a.grad, 4.0)
    np.testing.assert_allclose(b.grad, 3.0)
    np.testing.assert_allclose(c.grad, 1.0)


def test_chain_rule():
    a = Tensor(3, requires_grad=True)
    b = Tensor(4, requires_grad=True)

    c = a + b
    d = c * 5

    d.backward()

    np.testing.assert_allclose(a.grad, 5.0)
    np.testing.assert_allclose(b.grad, 5.0)
    np.testing.assert_allclose(c.grad, 5.0)
    np.testing.assert_allclose(d.grad, 1.0)


def test_shared_node():
    a = Tensor(2, requires_grad=True)
    b = Tensor(3, requires_grad=True)

    c = a * b
    d = c + c

    d.backward()

    np.testing.assert_allclose(a.grad, 6.0)
    np.testing.assert_allclose(b.grad, 4.0)
    np.testing.assert_allclose(c.grad, 2.0)
    np.testing.assert_allclose(d.grad, 1.0)


def test_self_multiplication():
    a = Tensor(5, requires_grad=True)

    b = a * a
    b.backward()

    np.testing.assert_allclose(a.grad, 10.0)
    np.testing.assert_allclose(b.grad, 1.0)


@pytest.mark.parametrize(
    "operation, expected_left, expected_right",
    [
        (operator.add, 1.0, 1.0),
        (operator.mul, 4.0, 3.0),
    ]
)
@pytest.mark.parametrize(
    "left, right",
    [
        (True, False),
        (False, True),
    ]
)
def test_requires_grad_false(
    operation,
    expected_left,
    expected_right,
    left,
    right
):
    a = Tensor(3, requires_grad=left)
    b = Tensor(4, requires_grad=right)

    c = operation(a, b)
    c.backward()

    if left:
        np.testing.assert_allclose(
            a.grad, expected_left
        )
    else:
        assert a.grad is None

    if right:
        np.testing.assert_allclose(
            b.grad, expected_right
        )
    else:
        assert b.grad is None

    np.testing.assert_allclose(c.grad, 1.0)


def test_sum_backward():
    a = Tensor([2, 4, 6], requires_grad=True)
    b = a.sum()
    b.backward()

    np.testing.assert_allclose(a.grad, [1, 1, 1])


def test_mean_backward():
    a = Tensor([2, 4, 6], requires_grad=True)
    b = a.mean()
    b.backward()

    np.testing.assert_allclose(a.grad, [1/3, 1/3, 1/3])


def test_sum_chain_rule():
    a = Tensor([2, 4, 6], requires_grad=True)
    b = a.sum() * 5
    b.backward()

    np.testing.assert_allclose(a.grad, [5, 5, 5])


def test_mean_chain_rule():
    a = Tensor([2, 4, 6], requires_grad=True)
    b = a.mean() * 6
    b.backward()

    np.testing.assert_allclose(a.grad, [2, 2, 2])


@pytest.mark.parametrize("method", ["sum", "mean"])
def test_reduction_without_grad(method):
    a = Tensor([2, 4, 6])
    b = getattr(a, method)()

    assert b.requires_grad is False
    assert b._prev == ()
    assert b.grad is None
