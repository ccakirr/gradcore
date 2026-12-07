import numpy as np
from gradcore import Tensor


def test_scalar_creation():
    tensor = Tensor(5)

    assert tensor.data == 5.0
    assert tensor.shape == ()
    assert tensor.ndim == 0
    assert tensor.size == 1


def test_vector_creation():
    tensor = Tensor([1, 2, 3])

    np.testing.assert_array_equal(
        tensor.data, [1.0, 2.0, 3.0]
    )

    assert tensor.shape == (3,)
    assert tensor.ndim == 1
    assert tensor.size == 3


def test_matrix_creation():
    tensor = Tensor([[1, 2], [3, 4]])

    np.testing.assert_array_equal(
        tensor.data,
        [[1.0, 2.0], [3.0, 4.0]]
    )

    assert tensor.shape == (2, 2)
    assert tensor.ndim == 2
    assert tensor.size == 4


def test_shape_ndim_size():
    tensor = Tensor([
        [1, 2, 3],
        [4, 5, 6]
    ])

    assert tensor.shape == (2, 3)
    assert tensor.ndim == 2
    assert tensor.size == 6


def test_dtype():
    tensor = Tensor([1, 2, 3])

    assert tensor.dtype == np.float64


def test_default_attributes():
    tensor = Tensor(5)

    assert tensor.requires_grad is False
    assert tensor.grad is None
    assert tensor._prev == ()
    assert tensor._op == ""
    assert callable(tensor._backward)
    assert tensor._backward() is None
