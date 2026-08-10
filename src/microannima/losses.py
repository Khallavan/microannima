"""Pure regression losses provided by MicroANNima."""

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike


def _regression_errors(
    predictions: ArrayLike,
    targets: ArrayLike,
    loss: str,
    /,
) -> Array:
    predicted_values = jnp.asarray(predictions)
    target_values = jnp.asarray(targets)

    if predicted_values.shape != target_values.shape:
        raise ValueError(
            f"{loss} predictions and targets must have exactly the same shape, "
            f"got {predicted_values.shape} and {target_values.shape}"
        )
    if jnp.iscomplexobj(predicted_values) or jnp.iscomplexobj(target_values):
        raise TypeError(f"{loss} requires real numeric inputs")
    if predicted_values.size == 0:
        raise ValueError(f"{loss} inputs must contain at least one element")

    dtype = jnp.result_type(predicted_values, target_values, 0.0)
    return predicted_values.astype(dtype) - target_values.astype(dtype)


def mse(predictions: ArrayLike, targets: ArrayLike, /) -> Array:
    """Return the all-element mean squared error as a scalar JAX array.

    Predictions and targets must be non-empty, real numeric values with exactly
    the same shape. JAX promotes both inputs to a common floating dtype before
    subtraction.
    """
    errors = _regression_errors(predictions, targets, "mse")
    return jnp.mean(jnp.square(errors))


def mae(predictions: ArrayLike, targets: ArrayLike, /) -> Array:
    """Return the all-element mean absolute error as a scalar JAX array.

    Predictions and targets must be non-empty, real numeric values with exactly
    the same shape. JAX promotes both inputs to a common floating dtype before
    subtraction.
    """
    errors = _regression_errors(predictions, targets, "mae")
    return jnp.mean(jnp.abs(errors))


mean_absolute_error = mae
mean_squared_error = mse


__all__ = ["mae", "mean_absolute_error", "mean_squared_error", "mse"]
