"""Metrics shared by the built-in trial executors."""

from ..base.core import get_array_module


def gradient_norm(parameters) -> float | None:
    gradients = [param.grad.data for param in parameters if param.grad is not None]
    if not gradients:
        return None
    backend = get_array_module(gradients[0])
    norms = backend.stack([backend.linalg.norm(gradient.ravel()) for gradient in gradients])
    return float(backend.linalg.norm(norms).item())
