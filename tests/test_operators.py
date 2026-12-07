import operator
import pytest

import numpy as np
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


def test_transpose_forward():
    a = Tensor([[1, 2, 3], [4, 5, 6]])
    b = a.transpose()

    np.testing.assert_array_equal(
        b.data, [[1, 4], [2, 5], [3, 6]]
    )
    assert b.shape == (3, 2)


def test_transpose_without_grad():
    a = Tensor([[1, 2], [3, 4]])
    b = a.transpose()

    assert b.requires_grad is False
    assert b._prev == ()
    assert b.grad is None


def test_transpose_double():
    a = Tensor([[1, 2, 3], [4, 5, 6]])

    np.testing.assert_array_equal(
        a.transpose().transpose().data, a.data
    )


def test_matmul_forward():
    a = Tensor([[1, 2, 3], [4, 5, 6]])
    b = Tensor([[7, 8], [9, 10], [11, 12]])

    c = a @ b

    np.testing.assert_allclose(
        c.data, [[58, 64], [139, 154]]
    )
    assert c.shape == (2, 2)


def test_matmul_non_tensor():
    a = Tensor([[1, 2], [3, 4]])
    b = [[5, 6], [7, 8]]

    c = a @ b

    np.testing.assert_allclose(
        c.data, [[19, 22], [43, 50]]
    )


def test_matmul_graph():
    a = Tensor([[1, 2]], requires_grad=True)
    b = Tensor([[3], [4]])

    c = a @ b

    assert c._prev == (a, b)
    assert c._op == "matmul"
    assert c.requires_grad is True


@pytest.mark.parametrize(
    "a_grad,b_grad,expected",
    [
        (False, False, False),
        (True, False, True),
        (False, True, True),
        (True, True, True),
    ],
)
def test_matmul_requires_grad(a_grad, b_grad, expected):
    a = Tensor([[1, 2]], requires_grad=a_grad)
    b = Tensor([[3], [4]], requires_grad=b_grad)

    c = a @ b

    assert c.requires_grad is expected

    if not expected:
        assert c._prev == ()
        assert c.grad is None


def test_matmul_incompatible_shapes():
    a = Tensor(np.ones((2, 3)))
    b = Tensor(np.ones((2, 4)))

    with pytest.raises(ValueError, match="Incompatible shapes"):
        a @ b


@pytest.mark.parametrize(
    "a_shape,b_shape",
    [
        ((3,), (3,)),
        ((2, 3), (3,)),
        ((3,), (3, 2)),
        ((2, 3, 4), (2, 4, 5)),
        ((2, 3, 4), (4, 5)),
        ((), (2, 2)),
    ],
)
def test_matmul_invalid_dimensions(a_shape, b_shape):
    a = Tensor(np.ones(a_shape))
    b = Tensor(np.ones(b_shape))

    with pytest.raises(ValueError, match="2D tensors"):
        a @ b


def test_exp_forward():
    a = Tensor([-1, 0, 1, 2])
    b = a.exp()

    np.testing.assert_allclose(b.data, np.exp(a.data))
    assert b.shape == a.shape


def test_exp_graph():
    a = Tensor([1, 2], requires_grad=True)
    b = a.exp()

    assert b.requires_grad is True
    assert b._prev == (a,)
    assert b._op == "exp"


def test_exp_without_grad():
    a = Tensor([1, 2])
    b = a.exp()

    assert b.requires_grad is False
    assert b._prev == ()
    assert b.grad is None


def test_log_forward():
    a = Tensor([0.5, 1, 2, 4])
    b = a.log()

    np.testing.assert_allclose(b.data, np.log(a.data))
    assert b.shape == a.shape


def test_log_graph():
    a = Tensor([1, 2], requires_grad=True)
    b = a.log()

    assert b.requires_grad is True
    assert b._prev == (a,)
    assert b._op == "log"


def test_log_without_grad():
    a = Tensor([1, 2])
    b = a.log()

    assert b.requires_grad is False
    assert b._prev == ()
    assert b.grad is None


@pytest.mark.parametrize("data", [
    0,
    -1,
    [1, 0, 2],
    [1, -2, 3],
])
def test_log_invalid_input(data):
    a = Tensor(data)

    with pytest.raises(ValueError, match="positive inputs"):
        a.log()


def test_relu_forward():
    a = Tensor([-3, -1, 0, 2, 4])
    b = a.relu()

    np.testing.assert_array_equal(b.data, [0, 0, 0, 2, 4])
    assert b.shape == a.shape


def test_relu_graph():
    a = Tensor([-1, 2], requires_grad=True)
    b = a.relu()

    assert b.requires_grad is True
    assert b._prev == (a,)
    assert b._op == "relu"


def test_relu_without_grad():
    a = Tensor([-1, 2])
    b = a.relu()

    assert b.requires_grad is False
    assert b._prev == ()
    assert b.grad is None
