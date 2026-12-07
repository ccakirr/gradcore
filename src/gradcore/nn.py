import numpy as np
from gradcore import Tensor
from abc import ABC, abstractmethod


class Module(ABC):

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        pass

    def parameters(self) -> list[Tensor]:
        params = []
        visited_params = set()
        visited_modules = set()

        def collect(module):
            if id(module) in visited_modules:
                return

            visited_modules.add(id(module))

            for value in vars(module).values():
                if isinstance(value, Tensor):
                    if value.requires_grad and id(value) not in visited_params:
                        params.append(value)
                        visited_params.add(id(value))

                elif isinstance(value, Module):
                    collect(value)

        collect(self)

        return params

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)


class Linear(Module):
    def __init__(self, in_features, out_features):
        if in_features <= 0 or out_features <= 0:
            raise ValueError("Linear dimensions must be positive.")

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
