"""Pure training operations provided by MicroANNima."""

from collections.abc import Callable, Mapping
from typing import Any

import jax
from jax import Array
from jax.typing import ArrayLike

from microannima import optimizers

type PyTree = Any


def evaluate_step(
    parameters: PyTree,
    features: ArrayLike,
    targets: ArrayLike,
    model: Callable[[ArrayLike, PyTree], Array],
    metrics: Mapping[str, Callable[[ArrayLike, ArrayLike], Array]],
    /,
) -> dict[str, Array]:
    """Return caller-named metric values for one evaluation batch.

    The model is applied once, then each metric is applied to its predictions and
    the targets. Model and metric validation remain delegated to their respective
    callables.
    """
    predictions = model(features, parameters)
    return {name: metric(predictions, targets) for name, metric in metrics.items()}


def predict_step(
    parameters: PyTree,
    features: ArrayLike,
    model: Callable[[ArrayLike, PyTree], Array],
    /,
) -> Array:
    """Return model outputs directly for exactly one generic features batch.

    The model is invoked exactly once as ``model(features, parameters)``. Its Array
    result is returned directly, preserving model-defined shape, dtype, and identity
    where observable. This operation performs no conversion, copying, validation,
    batching, aggregation, finiteness filtering, or mutation, and introduces no
    hidden state. A deterministic model therefore produces deterministic output.

    Model exceptions propagate unchanged. Capture the model in a closure when using
    this function with ``jax.jit``, as with the other step operations.
    """
    return model(features, parameters)


def train_step(
    parameters: PyTree,
    features: ArrayLike,
    targets: ArrayLike,
    model: Callable[[ArrayLike, PyTree], Array],
    loss: Callable[[ArrayLike, ArrayLike], Array],
    learning_rate: ArrayLike,
    /,
) -> tuple[PyTree, Array, PyTree]:
    """Return parameters, pre-update loss, and gradients for one SGD batch step.

    The model and loss callables are captured naturally when this function is used
    inside a JIT-compiled closure. Model, loss, differentiation, and SGD validation
    remain delegated to their respective boundaries.
    """

    def objective(current_parameters: PyTree) -> Array:
        return loss(model(features, current_parameters), targets)

    loss_value, gradients = jax.value_and_grad(objective)(parameters)
    updated_parameters = optimizers.sgd(parameters, gradients, learning_rate)
    return updated_parameters, loss_value, gradients


__all__ = ["evaluate_step", "predict_step", "train_step"]
