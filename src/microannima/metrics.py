"""Stateless regression metrics provided by MicroANNima."""

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from microannima.losses import mean_absolute_error, mean_squared_error


def root_mean_squared_error(predictions: ArrayLike, targets: ArrayLike, /) -> Array:
    """Return the square root of the shared scalar mean squared error."""
    return jnp.sqrt(mean_squared_error(predictions, targets))


__all__ = [
    "mean_absolute_error",
    "mean_squared_error",
    "root_mean_squared_error",
]
