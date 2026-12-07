import numpy as np
from gradcore import Tensor
from abc import ABC, abstractmethod


class Module(ABC):

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        pass

    def parameters(self) -> list[Tensor]:
        params = []

        for value in vars(self).values():
            if isinstance(value, Tensor):
                if value.requires_grad:
                    params.append(value)

            elif isinstance(value, Module):
                params.extend(value.parameters())

        return params

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)


class Linear(Module):
    def __init__(self, in_features, out_features):
        self.weights = Tensor(
            np.random.randn(in_features, out_features)
            * np.sqrt(2 / in_features),  # He Initialization
            requires_grad=True
        )
        self.bias = Tensor(np.zeros((1, out_features)), requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weights + self.bias


class MLP(Module):
    def __init__(self, in_features, hidden_features, out_features):
        self.fc1 = Linear(in_features, hidden_features)
        self.fc2 = Linear(hidden_features, out_features)

    def forward(self, x):
        x = self.fc1(x).relu()
        return self.fc2(x)
