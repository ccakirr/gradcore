import numpy as np
import pytest

from gradcore import Tensor, Module, Linear, MLP, SGD


# =========================
# Module Tests
# =========================

def test_module_is_abstract():
    with pytest.raises(TypeError):
        Module()


def test_module_call():
    class Identity(Module):
        def forward(self, x):
            return x

    x = Tensor([1, 2, 3])
    model = Identity()

    assert model(x) is x


def test_module_without_parameters():
    class Identity(Module):
        def forward(self, x):
            return x

    assert Identity().parameters() == []


def test_module_parameter_discovery():
    class CustomModule(Module):
        def __init__(self):
            self.weight = Tensor([1, 2], requires_grad=True)
            self.constant = Tensor([3, 4])
            self.name = "CustomModule"

        def forward(self, x):
            return x * self.weight

    model = CustomModule()

    assert model.parameters() == [model.weight]


# =========================
# Linear Tests
# =========================

def test_linear_initialization():
    layer = Linear(3, 4)

    assert layer.weights.shape == (3, 4)
    assert layer.bias.shape == (1, 4)

    assert layer.weights.requires_grad
    assert layer.bias.requires_grad

    np.testing.assert_array_equal(
        layer.bias.data, np.zeros((1, 4))
    )


def test_linear_parameters():
    layer = Linear(2, 4)

    params = layer.parameters()

    assert len(params) == 2
    assert params[0] is layer.weights
    assert params[1] is layer.bias
    assert sum(p.size for p in params) == 12


def test_linear_forward_shape():
    layer = Linear(2, 4)
    x = Tensor(np.ones((3, 2)))

    output = layer(x)

    assert output.shape == (3, 4)


def test_linear_forward_values():
    layer = Linear(2, 2)

    layer.weights.data[:] = [[1, 2], [3, 4]]
    layer.bias.data[:] = [[1, 2]]

    x = Tensor([[1, 2], [3, 4]])
    output = layer(x)

    np.testing.assert_allclose(
        output.data,
        [[8, 12], [16, 24]]
    )


def test_linear_backward():
    layer = Linear(2, 4)

    x = Tensor([
        [1, 2],
        [3, 4],
        [5, 6]
    ])

    layer(x).sum().backward()

    np.testing.assert_allclose(
        layer.weights.grad,
        [[9, 9, 9, 9], [12, 12, 12, 12]]
    )

    np.testing.assert_allclose(
        layer.bias.grad,
        [[3, 3, 3, 3]]
    )


def test_linear_invalid_input_shape():
    layer = Linear(2, 4)
    x = Tensor(np.ones((3, 5)))

    with pytest.raises(ValueError):
        layer(x)


# =========================
# MLP Tests
# =========================

def test_mlp_forward_shape():
    model = MLP(2, 8, 3)
    x = Tensor(np.ones((5, 2)))

    assert model(x).shape == (5, 3)


def test_mlp_parameter_discovery():
    model = MLP(2, 4, 2)

    params = model.parameters()

    assert len(params) == 4

    assert [p.shape for p in params] == [
        (2, 4),
        (1, 4),
        (4, 2),
        (1, 2)
    ]

    assert sum(p.size for p in params) == 22


def test_mlp_relu_activation():
    model = MLP(2, 2, 2)

    model.fc1.weights.data[:] = np.eye(2)
    model.fc2.weights.data[:] = np.eye(2)

    x = Tensor([[-2, 3]])

    np.testing.assert_allclose(
        model(x).data,
        [[0, 3]]
    )


def test_mlp_backward():
    model = MLP(2, 2, 2)

    model.fc1.weights.data[:] = np.eye(2)
    model.fc2.weights.data[:] = [[1, 2], [3, 4]]

    x = Tensor([[1, 2]])

    model(x).sum().backward()

    np.testing.assert_allclose(
        model.fc1.weights.grad,
        [[3, 7], [6, 14]]
    )

    np.testing.assert_allclose(
        model.fc1.bias.grad,
        [[3, 7]]
    )

    np.testing.assert_allclose(
        model.fc2.weights.grad,
        [[1, 1], [2, 2]]
    )

    np.testing.assert_allclose(
        model.fc2.bias.grad,
        [[1, 1]]
    )


def test_mlp_optimizer_step():
    model = MLP(2, 2, 2)

    model.fc1.weights.data[:] = np.eye(2)
    model.fc2.weights.data[:] = np.eye(2)

    optimizer = SGD(model.parameters(), lr=0.1)

    before = [
        p.data.copy()
        for p in model.parameters()
    ]

    x = Tensor([[1, 2]])

    optimizer.zero_grad()
    model(x).sum().backward()
    optimizer.step()

    for param, old_data in zip(model.parameters(), before):
        np.testing.assert_allclose(
            param.data,
            old_data - 0.1 * param.grad
        )
