import numpy as np

from gradcore import Tensor, SGD


def test_sgd_step():
    w = Tensor(2.0, requires_grad=True)
    optimizer = SGD([w], lr=0.1)

    (w * w).backward()
    optimizer.step()

    np.testing.assert_allclose(w.data, 1.6)


def test_sgd_multiple_parameters():
    w = Tensor(2.0, requires_grad=True)
    b = Tensor(3.0, requires_grad=True)

    optimizer = SGD([w, b], lr=0.1)

    (w * b).backward()
    optimizer.step()

    np.testing.assert_allclose(w.data, 1.7)
    np.testing.assert_allclose(b.data, 2.8)


def test_sgd_zero_grad():
    w = Tensor([1, 2, 3], requires_grad=True)
    optimizer = SGD([w])

    (w * 2).sum().backward()
    optimizer.zero_grad()

    np.testing.assert_array_equal(w.grad, [0, 0, 0])


def test_sgd_without_gradient():
    w = Tensor(5.0, requires_grad=True)
    optimizer = SGD([w])

    optimizer.step()

    assert w.data == 5.0
