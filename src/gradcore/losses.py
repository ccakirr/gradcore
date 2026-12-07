from gradcore.tensor import Tensor
import numpy as np


def cross_entropy(logits: Tensor, targets) -> Tensor:
    targets = np.array(targets)

    if logits.ndim != 2 or logits.size == 0:
        raise ValueError("Logits must be a non-empty 2D tensor.")

    if not np.all(np.isfinite(logits.data)):
        raise ValueError("Logits must contain finite values.")

    if targets.shape != (logits.shape[0],):
        raise ValueError("Invalid targets shape.")

    if not np.issubdtype(targets.dtype, np.integer):
        raise ValueError("Targets must contain integer class indices.")

    if np.any(targets < 0) or np.any(targets >= logits.shape[1]):
        raise ValueError("Target class index out of range.")

    max_values = np.max(logits.data, axis=-1, keepdims=True)
    shifted = logits.data - max_values
    exp_values = np.exp(shifted)
    sum_values = np.sum(exp_values, axis=-1)
    log_sum = np.log(sum_values)
    correct_logits = shifted[np.arange(logits.shape[0]), targets]

    losses = log_sum - correct_logits
    result = Tensor(np.mean(losses), logits.requires_grad)

    if result.requires_grad:
        result._prev = (logits,)
        result._op = "cross_entropy"

        def backward():
            if logits.grad is None:
                logits.grad = np.zeros_like(logits.data)

            probs = exp_values / np.sum(
                exp_values, axis=-1, keepdims=True
            )

            gradient = probs.copy()
            gradient[np.arange(logits.shape[0]), targets] -= 1
            gradient /= logits.shape[0]

            logits.grad += gradient * result.grad

        result._backward = backward

    return result
