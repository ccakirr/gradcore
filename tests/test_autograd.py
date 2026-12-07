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


def test_transpose_backward():
    a = Tensor(
        [[1, 2, 3], [4, 5, 6]], requires_grad=True
    )

    b = a.transpose().sum()
    b.backward()

    np.testing.assert_allclose(
        a.grad, np.ones_like(a.data)
    )


def test_transpose_chain_rule():
    a = Tensor(
        [[1, 2, 3], [4, 5, 6]], requires_grad=True
    )
    weights = Tensor([[10, 40], [20, 50], [30, 60]])

    b = (a.transpose() * weights).sum()
    b.backward()

    np.testing.assert_allclose(
        a.grad, [[10, 20, 30], [40, 50, 60]]
    )


def test_matmul_backward():
    a = Tensor([[1, 2]], requires_grad=True)
    b = Tensor([[3, 4], [5, 6]], requires_grad=True)

    loss = (a @ b).sum()
    loss.backward()

    np.testing.assert_allclose(a.grad, [[7, 11]])
    np.testing.assert_allclose(
        b.grad, [[1, 1], [2, 2]]
    )


def test_matmul_backward_rectangular():
    a = Tensor(
        [[1, 2, 3], [4, 5, 6]],
        requires_grad=True
    )
    b = Tensor(
        [[7, 8], [9, 10], [11, 12]],
        requires_grad=True
    )

    loss = (a @ b).sum()
    loss.backward()

    np.testing.assert_allclose(
        a.grad, [[15, 19, 23], [15, 19, 23]]
    )
    np.testing.assert_allclose(
        b.grad, [[5, 5], [7, 7], [9, 9]]
    )

    assert a.grad.shape == a.shape
    assert b.grad.shape == b.shape


def test_matmul_chain_rule():
    a = Tensor([[1, 2]], requires_grad=True)
    b = Tensor(
        [[3, 4], [5, 6]],
        requires_grad=True
    )
    weights = Tensor([[2, 3]])

    loss = ((a @ b) * weights).sum()
    loss.backward()

    np.testing.assert_allclose(a.grad, [[18, 28]])
    np.testing.assert_allclose(
        b.grad, [[2, 3], [4, 6]]
    )


def test_matmul_backward_left_only():
    a = Tensor([[1, 2]], requires_grad=True)
    b = Tensor([[3, 4], [5, 6]])

    loss = (a @ b).sum()
    loss.backward()

    np.testing.assert_allclose(a.grad, [[7, 11]])
    assert b.grad is None


def test_matmul_backward_right_only():
    a = Tensor([[1, 2]])
    b = Tensor(
        [[3, 4], [5, 6]],
        requires_grad=True
    )

    loss = (a @ b).sum()
    loss.backward()

    assert a.grad is None
    np.testing.assert_allclose(
        b.grad, [[1, 1], [2, 2]]
    )


def test_matmul_shared_tensor():
    a = Tensor(
        [[1, 2], [3, 4]],
        requires_grad=True
    )

    loss = (a @ a).sum()
    loss.backward()

    np.testing.assert_allclose(
        a.grad, [[7, 11], [9, 13]]
    )


def test_exp_backward():
    a = Tensor([-1, 0, 1, 2], requires_grad=True)

    loss = a.exp().sum()
    loss.backward()

    np.testing.assert_allclose(a.grad, np.exp(a.data))


def test_exp_chain_rule():
    a = Tensor([0, 1, 2], requires_grad=True)

    loss = (a.exp() * 3).sum()
    loss.backward()

    np.testing.assert_allclose(a.grad, 3 * np.exp(a.data))


def test_exp_shared_tensor():
    a = Tensor([0, 1, 2], requires_grad=True)

    b = a.exp()
    loss = (b + b).sum()
    loss.backward()

    np.testing.assert_allclose(a.grad, 2 * np.exp(a.data))


def test_log_backward():
    a = Tensor([0.5, 1, 2, 4], requires_grad=True)

    loss = a.log().sum()
    loss.backward()

    np.testing.assert_allclose(a.grad, [2, 1, 0.5, 0.25])


def test_log_chain_rule():
    a = Tensor([1, 2, 4], requires_grad=True)

    loss = (a.log() * 8).sum()
    loss.backward()

    np.testing.assert_allclose(a.grad, [8, 4, 2])


def test_log_shared_tensor():
    a = Tensor([1, 2, 4], requires_grad=True)

    b = a.log()
    loss = (b + b).sum()
    loss.backward()

    np.testing.assert_allclose(a.grad, [2, 1, 0.5])


def test_exp_log_inverse():
    a = Tensor([-2, -1, 0, 1, 2], requires_grad=True)

    b = a.exp().log()
    loss = b.sum()
    loss.backward()

    np.testing.assert_allclose(b.data, a.data, atol=1e-12)
    np.testing.assert_allclose(a.grad, np.ones_like(a.data))


def test_relu_backward():
    a = Tensor([-3, -1, 0, 2, 4], requires_grad=True)

    loss = a.relu().sum()
    loss.backward()

    np.testing.assert_allclose(a.grad, [0, 0, 0, 1, 1])


def test_relu_chain_rule():
    a = Tensor([-3, -1, 2, 4], requires_grad=True)
    weights = Tensor([5, 7, 3, 8])

    loss = (a.relu() * weights).sum()
    loss.backward()

    np.testing.assert_allclose(a.grad, [0, 0, 3, 8])


def test_relu_shared_tensor():
    a = Tensor([-2, 0, 3], requires_grad=True)

    b = a.relu()
    loss = (b + b).sum()
    loss.backward()

    np.testing.assert_allclose(a.grad, [0, 0, 2])


def test_relu_matrix_backward():
    a = Tensor(
        [[-1, 2], [3, -4]],
        requires_grad=True
    )

    loss = a.relu().sum()
    loss.backward()

    np.testing.assert_allclose(
        a.grad, [[0, 1], [1, 0]]
    )

    assert a.grad.shape == a.shape


def test_add_broadcast_vector():
    a = Tensor(
        [[1, 2], [3, 4], [5, 6]],
        requires_grad=True
    )
    b = Tensor([10, 20], requires_grad=True)

    (a + b).sum().backward()

    np.testing.assert_allclose(a.grad, np.ones((3, 2)))
    np.testing.assert_allclose(b.grad, [3, 3])
    assert b.grad.shape == b.shape


def test_add_broadcast_scalar():
    a = Tensor([1, 2, 3], requires_grad=True)
    b = Tensor(5, requires_grad=True)

    (a + b).sum().backward()

    np.testing.assert_allclose(a.grad, [1, 1, 1])
    np.testing.assert_allclose(b.grad, 3)
    assert b.grad.shape == ()


def test_add_broadcast_column():
    a = Tensor(
        [[1, 2], [3, 4], [5, 6]],
        requires_grad=True
    )
    b = Tensor([[10], [20], [30]], requires_grad=True)

    (a + b).sum().backward()

    np.testing.assert_allclose(a.grad, np.ones((3, 2)))
    np.testing.assert_allclose(b.grad, [[2], [2], [2]])
    assert b.grad.shape == (3, 1)


def test_add_broadcast_multiple_dimensions():
    a = Tensor(np.ones((4, 3, 2)), requires_grad=True)
    b = Tensor([1, 2], requires_grad=True)

    (a + b).sum().backward()

    np.testing.assert_allclose(a.grad, np.ones((4, 3, 2)))
    np.testing.assert_allclose(b.grad, [12, 12])


def test_add_broadcast_both_operands():
    a = Tensor([[1], [2], [3]], requires_grad=True)
    b = Tensor([[10, 20]], requires_grad=True)

    (a + b).sum().backward()

    np.testing.assert_allclose(a.grad, [[2], [2], [2]])
    np.testing.assert_allclose(b.grad, [[3, 3]])


def test_mul_broadcast_vector():
    a = Tensor(
        [[1, 2], [3, 4], [5, 6]],
        requires_grad=True
    )
    b = Tensor([10, 20], requires_grad=True)

    (a * b).sum().backward()

    np.testing.assert_allclose(
        a.grad, [[10, 20], [10, 20], [10, 20]]
    )
    np.testing.assert_allclose(b.grad, [9, 12])


def test_mul_broadcast_scalar():
    a = Tensor([1, 2, 3], requires_grad=True)
    b = Tensor(5, requires_grad=True)

    (a * b).sum().backward()

    np.testing.assert_allclose(a.grad, [5, 5, 5])
    np.testing.assert_allclose(b.grad, 6)


def test_mul_broadcast_both_operands():
    a = Tensor([[1], [2], [3]], requires_grad=True)
    b = Tensor([[10, 20]], requires_grad=True)

    (a * b).sum().backward()

    np.testing.assert_allclose(a.grad, [[30], [30], [30]])
    np.testing.assert_allclose(b.grad, [[6, 6]])


def test_zero_grad():
    a = Tensor([1, 2, 3], requires_grad=True)

    (a * 5).sum().backward()
    a.zero_grad()

    np.testing.assert_array_equal(a.grad, [0, 0, 0])
    assert a.grad.shape == a.shape


def test_zero_grad_preserves_data():
    a = Tensor([1, 2, 3], requires_grad=True)

    (a * 5).sum().backward()
    a.zero_grad()

    np.testing.assert_array_equal(a.data, [1, 2, 3])


def test_zero_grad_without_backward():
    a = Tensor([1, 2, 3], requires_grad=True)

    a.zero_grad()

    assert a.grad is None


def test_zero_grad_between_training_steps():
    w = Tensor(2, requires_grad=True)

    (w * 5).backward()
    assert w.grad == 5

    w.zero_grad()

    (w * 3).backward()
    assert w.grad == 3


def test_zero_grad_matrix():
    a = Tensor(
        [[1, 2], [3, 4]],
        requires_grad=True
    )

    (a * 5).sum().backward()
    a.zero_grad()

    np.testing.assert_array_equal(
        a.grad, [[0, 0], [0, 0]]
    )


def test_softmax_forward():
    a = Tensor([2, 1, 0])

    np.testing.assert_allclose(
        a.softmax().data,
        [0.66524096, 0.24472847, 0.09003057],
        atol=1e-7
    )


def test_softmax_batch():
    a = Tensor([[2, 4], [8, 3], [5, 5]])
    result = a.softmax()

    assert result.shape == a.shape
    np.testing.assert_allclose(
        result.data.sum(axis=-1), [1, 1, 1]
    )


def test_softmax_axis():
    a = Tensor([[2, 4], [8, 3], [5, 5]])

    np.testing.assert_allclose(
        a.softmax(axis=0).data.sum(axis=0),
        [1, 1]
    )


def test_softmax_numerical_stability():
    a = Tensor([1000, 1001, 1002])
    b = Tensor([-2, -1, 0])

    np.testing.assert_allclose(
        a.softmax().data, b.softmax().data
    )


def test_softmax_backward():
    a = Tensor([2, 1, 0], requires_grad=True)
    loss = (a.softmax() * Tensor([2, 3, 4])).sum()

    loss.backward()

    np.testing.assert_allclose(
        a.grad,
        [-0.28258745, 0.14077036, 0.14181709],
        atol=1e-7
    )


def test_softmax_sum_backward():
    a = Tensor([2, 1, 0], requires_grad=True)

    a.softmax().sum().backward()

    np.testing.assert_allclose(
        a.grad, [0, 0, 0], atol=1e-10
    )


def test_softmax_invalid_inputs():
    for data in [[], 5, [np.nan, 1], [np.inf, 1]]:
        with pytest.raises(ValueError):
            Tensor(data).softmax()


def test_softmax_without_grad():
    a = Tensor([1, 2, 3])
    result = a.softmax()

    assert not result.requires_grad
    assert result._prev == ()
    assert result.grad is None
