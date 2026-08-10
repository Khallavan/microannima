"""Stateless regression metrics provided by MicroANNima."""

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from microannima.losses import mae, mse


def rmse(predictions: ArrayLike, targets: ArrayLike, /) -> Array:
    """Return the square root of the shared scalar mean squared error."""
    return jnp.sqrt(mse(predictions, targets))


mean_absolute_error = mae
mean_squared_error = mse
root_mean_squared_error = rmse


__all__ = [
    "mae",
    "mean_absolute_error",
    "mean_squared_error",
    "mse",
    "rmse",
    "root_mean_squared_error",
]
