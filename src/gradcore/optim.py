import numpy as np
from gradcore import Tensor


class SGD:
    def __init__(self, parameters, lr=0.01):
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError(
                "Learning rate must be positive and finite."
            )

        self.parameters = []
        self.lr = lr

        visited = set()

        for param in parameters:
            if not isinstance(param, Tensor):
                raise TypeError("Parameters must be Tensor objects.")

            if id(param) not in visited:
                self.parameters.append(param)
                visited.add(id(param))

    def step(self):
        for param in self.parameters:
            if param.grad is not None:
                param.data -= self.lr * param.grad

    def zero_grad(self):
        for param in self.parameters:
            param.zero_grad()
