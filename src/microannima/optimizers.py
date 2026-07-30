"""Stateless functional optimizers provided by MicroANNima."""

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array, core
from jax.typing import ArrayLike

type PyTree = Any


def sgd(
    parameters: PyTree,
    gradients: PyTree,
    learning_rate: ArrayLike,
    /,
) -> PyTree:
    """Return one stateless stochastic-gradient-descent parameter update.

    Parameter and gradient pytrees must have identical structures. Corresponding
    leaves must be real floating-point values with exactly matching shapes. The
    learning rate must be a real floating-point scalar; positive finite values are
    validated when concrete and remain a caller precondition when traced.
    """
    if jax.tree.structure(parameters) != jax.tree.structure(gradients):
        raise ValueError(
            "sgd parameters and gradients must have identical pytree structures"
        )

    rate = jnp.asarray(learning_rate)
    if rate.ndim != 0:
        raise ValueError(f"sgd learning_rate must be a scalar, got shape {rate.shape}")
    if not jnp.issubdtype(rate.dtype, jnp.floating):
        raise TypeError(
            f"sgd learning_rate must be real floating-point, got dtype {rate.dtype}"
        )
    if not isinstance(rate, core.Tracer) and (
        not bool(jnp.isfinite(rate)) or bool(rate <= 0)
    ):
        raise ValueError("sgd learning_rate must be positive and finite")

    def update(parameter: ArrayLike, gradient: ArrayLike) -> Array:
        parameter_value = jnp.asarray(parameter)
        gradient_value = jnp.asarray(gradient)
        if not jnp.issubdtype(parameter_value.dtype, jnp.floating):
            raise TypeError(
                "sgd parameters must contain real floating-point leaves, "
                f"got dtype {parameter_value.dtype}"
            )
        if not jnp.issubdtype(gradient_value.dtype, jnp.floating):
            raise TypeError(
                "sgd gradients must contain real floating-point leaves, "
                f"got dtype {gradient_value.dtype}"
            )
        if parameter_value.shape != gradient_value.shape:
            raise ValueError(
                "sgd corresponding leaves must have exactly the same shape, "
                f"got {parameter_value.shape} and {gradient_value.shape}"
            )
        return parameter_value - rate * gradient_value

    return jax.tree.map(update, parameters, gradients)


__all__ = ["sgd"]
