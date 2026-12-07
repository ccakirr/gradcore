import numpy as np


class Tensor():
    def __init__(self, data, requires_grad: bool = False):
        self.data = np.array(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = None
        self._prev = ()
        self._op = ""
        self._backward = lambda: None

    @property
    def shape(self):
        return self.data.shape

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    def __add__(self, other) -> "Tensor":
        if not isinstance(other, Tensor):
            other = Tensor(other)
        if self.requires_grad or other.requires_grad:
            result = Tensor(other.data + self.data, True)
            result._prev = (self, other)
            result._op = "add"

            def backward():
                if self.requires_grad:
                    if self.grad is None:
                        self.grad = np.zeros_like(self.data)
                    self.grad += _unbroadcast(result.grad, self.shape)

                if other.requires_grad:
                    if other.grad is None:
                        other.grad = np.zeros_like(other.data)
                    other.grad += _unbroadcast(result.grad, other.shape)

            result._backward = backward
        else:
            result = Tensor(other.data + self.data, False)

        return result

    def __mul__(self, other) -> "Tensor":
        if not isinstance(other, Tensor):
            other = Tensor(other)
        if self.requires_grad or other.requires_grad:
            result = Tensor(other.data * self.data, True)
            result._prev = (self, other)
            result._op = "mul"

            def backward():
                if self.requires_grad:
                    if self.grad is None:
                        self.grad = np.zeros_like(self.data)
                    self.grad += _unbroadcast(
                        result.grad * other.data,
                        self.shape
                    )

                if other.requires_grad:
                    if other.grad is None:
                        other.grad = np.zeros_like(other.data)
                    other.grad += _unbroadcast(
                        result.grad * self.data,
                        other.shape
                    )

            result._backward = backward
        else:
            result = Tensor(other.data * self.data, False)

        return result

    def __radd__(self, other) -> "Tensor":
        return self.__add__(other)

    def __rmul__(self, other) -> "Tensor":
        return self.__mul__(other)

    def backward(self):
        if not self.requires_grad:
            raise RuntimeError(
                "Cannot call backward on a tensor without gradients."
            )

        topo = []
        visited = set()

        def build_topo(tensor):
            if tensor in visited:
                return

            for t in tensor._prev:
                build_topo(t)

            topo.append(tensor)
            visited.add(tensor)

        build_topo(self)

        for tensor in topo:
            if tensor._prev:
                tensor.grad = None

        if self.grad is None:
            self.grad = np.ones_like(self.data)
        else:
            self.grad += np.ones_like(self.data)

        for t in reversed(topo):
            t._backward()

    def sum(self) -> "Tensor":
        result = Tensor(np.sum(self.data), self.requires_grad)

        if result.requires_grad:
            result._prev = (self,)
            result._op = "sum"

            def backward():
                if self.requires_grad:
                    if self.grad is None:
                        self.grad = np.zeros_like(self.data)
                    self.grad += result.grad * np.ones_like(self.data)

            result._backward = backward

        return result

    def mean(self) -> "Tensor":
        if self.size == 0:
            raise ValueError("Cannot calculate mean of an empty tensor.")

        result = Tensor(np.mean(self.data), self.requires_grad)

        if result.requires_grad:
            result._prev = (self,)
            result._op = "mean"

            def backward():
                if self.requires_grad:
                    if self.grad is None:
                        self.grad = np.zeros_like(self.data)
                    self.grad += (
                        (result.grad * np.ones_like(self.data)) / self.size
                    )

            result._backward = backward

        return result

    def transpose(self) -> "Tensor":
        result = Tensor(np.transpose(self.data), self.requires_grad)

        if result.requires_grad:
            result._prev = (self,)
            result._op = "transpose"

            def backward():
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += np.transpose(result.grad)

            result._backward = backward

        return result

    def __matmul__(self, other) -> "Tensor":
        if not isinstance(other, Tensor):
            other = Tensor(other)

        if self.ndim != 2 or other.ndim != 2:
            raise ValueError(
                "Matrix multiplication requires two 2D tensors."
            )

        if self.shape[1] != other.shape[0]:
            raise ValueError(
                f"Incompatible shapes: {self.shape} and {other.shape}"
            )

        result = Tensor(
            np.matmul(self.data, other.data),
            self.requires_grad or other.requires_grad
        )

        if result.requires_grad:
            result._prev = (self, other)
            result._op = "matmul"

            def backward():
                if self.requires_grad:
                    if self.grad is None:
                        self.grad = np.zeros_like(self.data)

                    self.grad += result.grad @ other.data.T

                if other.requires_grad:
                    if other.grad is None:
                        other.grad = np.zeros_like(other.data)

                    other.grad += self.data.T @ result.grad

            result._backward = backward

        return result

    def exp(self) -> "Tensor":
        result = Tensor(np.exp(self.data), self.requires_grad)

        if result.requires_grad:
            result._prev = (self,)
            result._op = "exp"

            def backward():
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += result.grad * result.data

            result._backward = backward

        return result

    def log(self) -> "Tensor":
        if np.any(self.data <= 0):
            raise ValueError("Logarithm requires positive inputs.")
        if not np.all(np.isfinite(self.data)):
            raise ValueError("Logarithm requires finite inputs.")
        if np.any(self.data <= 0):
            raise ValueError("Logarithm requires positive inputs.")

        result = Tensor(np.log(self.data), self.requires_grad)

        if result.requires_grad:
            result._prev = (self,)
            result._op = "log"

            def backward():
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += result.grad / self.data

            result._backward = backward

        return result

    def relu(self) -> "Tensor":
        result = Tensor(np.maximum(0, self.data), self.requires_grad)

        if result.requires_grad:
            result._prev = (self,)
            result._op = "relu"

            def backward():
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += result.grad * (self.data > 0)

            result._backward = backward

        return result

    def zero_grad(self) -> None:
        if self.grad is not None:
            self.grad = np.zeros_like(self.data)

    def softmax(self, axis=-1) -> "Tensor":
        if self.ndim == 0 or self.size == 0:
            raise ValueError(
                "Softmax requires a non-empty tensor with at "
                "least one dimension."
                )

        if not np.all(np.isfinite(self.data)):
            raise ValueError("Softmax requires finite values.")

        max_values = np.max(self.data, axis=axis, keepdims=True)
        shifted = self.data - max_values
        exp_values = np.exp(shifted)
        sum_values = np.sum(exp_values, axis=axis, keepdims=True)
        result = Tensor(exp_values / sum_values, self.requires_grad)

        if result.requires_grad:
            result._prev = (self,)
            result._op = "softmax"

            def backward():
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)

                weighted_sum = np.sum(
                    result.data * result.grad,
                    axis=axis,
                    keepdims=True
                )
                self.grad += result.data * (result.grad - weighted_sum)

            result._backward = backward

        return result


def _unbroadcast(grad, target_shape):
    while grad.ndim > len(target_shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(target_shape):
        if size == 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad
