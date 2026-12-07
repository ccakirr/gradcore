import numpy as np
import pytest

from gradcore import Tensor, cross_entropy


def test_cross_entropy_forward():
    logits = Tensor([[2, 1, 0]])
    loss = cross_entropy(logits, [0])

    assert loss.shape == ()
    assert loss.data == pytest.approx(0.4076059644)


def test_cross_entropy_backward():
    logits = Tensor([[2, 1, 0]], requires_grad=True)

    cross_entropy(logits, [0]).backward()

    np.testing.assert_allclose(
        logits.grad,
        [[-0.33475904, 0.24472847, 0.09003057]],
        atol=1e-7
    )


def test_cross_entropy_batch():
    logits = Tensor(
        [[2, 1, 0], [1, 4, 2]],
        requires_grad=True
    )

    loss = cross_entropy(logits, [0, 1])

    expected = -np.log(
        [0.6652409558, 0.8437947345]
    ).mean()

    assert loss.data == pytest.approx(expected)

    loss.backward()

    expected_grad = logits.softmax().data.copy()
    expected_grad[[0, 1], [0, 1]] -= 1
    expected_grad /= 2

    np.testing.assert_allclose(logits.grad, expected_grad)


def test_cross_entropy_numerical_stability():
    logits = Tensor(
        [[1000, 0, -1000]],
        requires_grad=True
    )

    loss = cross_entropy(logits, [2])

    assert loss.data == pytest.approx(2000)

    loss.backward()

    np.testing.assert_allclose(
        logits.grad, [[1, 0, -1]]
    )


def test_cross_entropy_chain_rule():
    logits = Tensor([[2, 1, 0]], requires_grad=True)

    loss = cross_entropy(logits, [0]) * 3
    loss.backward()

    np.testing.assert_allclose(
        logits.grad,
        np.array([[-0.33475904, 0.24472847, 0.09003057]]) * 3,
        atol=1e-7
    )


def test_cross_entropy_without_grad():
    logits = Tensor([[2, 1, 0]])
    loss = cross_entropy(logits, [0])

    assert not loss.requires_grad
    assert loss._prev == ()


@pytest.mark.parametrize("data, targets", [
    ([1, 2, 3], [0]),
    ([], []),
    ([[np.nan, 1]], [0]),
    ([[np.inf, 1]], [0]),
    ([[1, 2]], [0, 1]),
    ([[1, 2]], [0.5]),
    ([[1, 2]], [-1]),
    ([[1, 2]], [2]),
])
def test_cross_entropy_invalid_inputs(data, targets):
    with pytest.raises(ValueError):
        cross_entropy(Tensor(data), targets)
