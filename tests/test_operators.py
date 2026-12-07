import operator
import pytest

from gradcore import Tensor


def test_add_tensor():
    a = Tensor(3)
    b = Tensor(4)

    c = a + b

    assert isinstance(c, Tensor)
    assert c.data == 7.0


def test_add_scalar():
    a = Tensor(3)
    c = a + 5

    assert c.data == 8.0


def test_radd():
    a = Tensor(3)
    c = 5 + a

    assert c.data == 8.0


def test_mul_tensor():
    a = Tensor(3)
    b = Tensor(4)

    c = a * b

    assert isinstance(c, Tensor)
    assert c.data == 12.0


def test_mul_scalar():
    a = Tensor(3)
    c = a * 5

    assert c.data == 15.0


def test_rmul():
    a = Tensor(3)
    c = 5 * a

    assert c.data == 15.0


@pytest.mark.parametrize(
    "operation, op_name",
    [
        (operator.add, "add"),
        (operator.mul, "mul"),
    ]
)
def test_computation_graph(operation, op_name):
    a = Tensor(3, requires_grad=True)
    b = Tensor(4, requires_grad=True)

    c = operation(a, b)

    assert c._prev[0] is a
    assert c._prev[1] is b
    assert c._op == op_name
    assert c.requires_grad is True
    assert c.grad is None


@pytest.mark.parametrize(
    "operation",
    [operator.add, operator.mul]
)
@pytest.mark.parametrize(
    "left, right, expected",
    [
        (False, False, False),
        (True, False, True),
        (False, True, True),
        (True, True, True),
    ]
)
def test_requires_grad_propagation(
    operation, left, right, expected
):
    a = Tensor(3, requires_grad=left)
    b = Tensor(4, requires_grad=right)

    c = operation(a, b)

    assert c.requires_grad is expected

    if not expected:
        assert c._prev == ()


def test_sum_forward():
    a = Tensor([2, 4, 6])
    b = a.sum()

    assert b.data == 12.0
    assert b.shape == ()


def test_mean_forward():
    a = Tensor([2, 4, 6])
    b = a.mean()

    assert b.data == 4.0
    assert b.shape == ()
