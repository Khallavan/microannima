"""Pure training operations provided by MicroANNima."""

from collections.abc import Callable
from typing import Any

import jax
from jax import Array
from jax.typing import ArrayLike

from microannima import optimizers

type PyTree = Any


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


__all__ = ["train_step"]
