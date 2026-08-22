"""Pure losses provided by MicroANNima."""

import jax.numpy as jnp
from jax import Array, core, nn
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
            + f"got {predicted_values.shape} and {target_values.shape}"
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


def bce_with_logits(
    logits: ArrayLike,
    targets: ArrayLike,
    /,
) -> Array:
    """Return stable all-element mean binary cross-entropy from logits.

    Logits and hard binary targets must be non-empty, real numeric values with
    exactly the same shape. Concrete targets are validated as finite values in
    ``{0, 1}``; target validity is a caller precondition under JAX tracing.
    """
    logit_values = jnp.asarray(logits)
    target_values = jnp.asarray(targets)

    if logit_values.shape != target_values.shape:
        raise ValueError(
            "bce_with_logits logits and targets must have "
            + f"exactly the same shape, got {logit_values.shape} and "
            + f"{target_values.shape}"
        )
    if jnp.iscomplexobj(logit_values) or jnp.iscomplexobj(target_values):
        raise TypeError("bce_with_logits requires real numeric inputs")
    if logit_values.size == 0:
        raise ValueError("bce_with_logits inputs must contain at least one element")
    if not isinstance(logit_values, core.Tracer) and not isinstance(
        target_values, core.Tracer
    ):
        valid_targets = jnp.all(
            jnp.isfinite(target_values) & ((target_values == 0) | (target_values == 1))
        )
        if not bool(valid_targets):
            raise ValueError(
                "bce_with_logits targets must contain only finite binary values 0 or 1"
            )

    dtype = jnp.result_type(logit_values, target_values, 0.0)
    logit_values = logit_values.astype(dtype)
    target_values = target_values.astype(dtype)
    losses = jnp.logaddexp(0, logit_values) - target_values * logit_values
    return jnp.mean(losses)


def cross_entropy_with_logits(
    logits: ArrayLike,
    targets: ArrayLike,
    /,
) -> Array:
    """Return stable mean multiclass cross-entropy from logits.

    Logits must have shape ``(..., classes)`` with at least two classes. Targets
    must be non-empty signed or unsigned integer class indices with shape
    ``logits.shape[:-1]``. Concrete targets are validated in ``[0, classes)``;
    target validity is a caller precondition under JAX tracing.
    """
    logit_values = jnp.asarray(logits)
    target_values = jnp.asarray(targets)

    if logit_values.ndim == 0:
        raise ValueError("cross_entropy_with_logits logits need at least one dimension")
    classes = logit_values.shape[-1]
    if classes < 2:
        raise ValueError("cross_entropy_with_logits logits need at least two classes")
    if target_values.shape != logit_values.shape[:-1]:
        raise ValueError(
            "cross_entropy_with_logits targets must exactly match logits.shape[:-1], "
            + f"got {target_values.shape} and {logit_values.shape[:-1]}"
        )
    if target_values.size == 0:
        raise ValueError("cross_entropy_with_logits targets must be non-empty")
    if jnp.iscomplexobj(logit_values):
        raise TypeError("cross_entropy_with_logits requires real logits")
    if not jnp.issubdtype(target_values.dtype, jnp.integer):
        raise TypeError(
            "cross_entropy_with_logits targets must have a signed or unsigned "
            + "integer dtype"
        )
    if not isinstance(target_values, core.Tracer):
        valid_targets = jnp.all((target_values >= 0) & (target_values < classes))
        if not bool(valid_targets):
            raise ValueError(
                f"cross_entropy_with_logits targets must be in [0, {classes})"
            )

    dtype = jnp.result_type(logit_values, 0.0)
    log_probabilities = nn.log_softmax(logit_values.astype(dtype), axis=-1)
    target_log_probabilities = jnp.take_along_axis(
        log_probabilities, target_values[..., None], axis=-1
    )[..., 0]
    return -jnp.mean(target_log_probabilities)


binary_cross_entropy_with_logits = bce_with_logits
mean_absolute_error = mae
mean_squared_error = mse


__all__ = [
    "bce_with_logits",
    "binary_cross_entropy_with_logits",
    "cross_entropy_with_logits",
    "mae",
    "mean_absolute_error",
    "mean_squared_error",
    "mse",
]
