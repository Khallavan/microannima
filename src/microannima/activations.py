"""Activation functions provided by MicroANNima."""

import jax.numpy as jnp
from jax import Array, lax
from jax.typing import ArrayLike


def _real_values(x: ArrayLike, activation: str, /) -> Array:
    values = jnp.asarray(x)
    if jnp.iscomplexobj(values):
        raise TypeError(f"{activation} requires real-valued input")
    return values


def identity(x: ArrayLike, /) -> Array:
    """Return real-valued inputs unchanged as a JAX array."""
    return _real_values(x, "identity")


# Linear activation is another name for the identity operation.
linear = identity


def sigmoid(x: ArrayLike, /) -> Array:
    """Apply sigmoid to real-valued inputs elementwise while preserving shape."""
    values = _real_values(x, "sigmoid")
    values = jnp.asarray(values, dtype=jnp.result_type(values, 0.0))

    exp_neg_abs = jnp.exp(-jnp.abs(values))
    return jnp.where(
        values >= 0,
        1 / (1 + exp_neg_abs),
        exp_neg_abs / (1 + exp_neg_abs),
    )


def tanh(x: ArrayLike, /) -> Array:
    """Apply hyperbolic tangent using JAX's stable elemental primitive."""
    values = _real_values(x, "tanh")
    values = jnp.asarray(values, dtype=jnp.result_type(values, 0.0))
    return lax.tanh(values)


def relu(x: ArrayLike, /) -> Array:
    """Apply rectified linear activation with a zero derivative at zero."""
    values = _real_values(x, "relu")
    return jnp.where(values <= 0, jnp.zeros_like(values), values)


def _gelu_approximate(values: Array, /) -> Array:
    sqrt_2_over_pi = jnp.asarray(jnp.sqrt(2 / jnp.pi), dtype=values.dtype)
    cdf = 0.5 * (1 + jnp.tanh(sqrt_2_over_pi * (values + 0.044715 * values**3)))
    return values * cdf


def _gelu_exact(values: Array, /) -> Array:
    sqrt_two = jnp.asarray(jnp.sqrt(2), dtype=values.dtype)
    cdf = 0.5 * (1 + lax.erf(values / sqrt_two))
    return values * cdf


def gelu(x: ArrayLike, /, *, approximate: bool = True) -> Array:
    """Apply exact or tanh-approximated Gaussian error linear activation."""
    values = _real_values(x, "gelu") * 1.0
    return lax.cond(approximate, _gelu_approximate, _gelu_exact, values)


def silu(x: ArrayLike, /) -> Array:
    """Apply sigmoid linear unit activation as ``x * sigmoid(x)``."""
    values = _real_values(x, "silu")
    return values * sigmoid(values)


# Swish is the established alias for sigmoid linear unit activation.
swish = silu


__all__ = [
    "gelu",
    "identity",
    "linear",
    "relu",
    "sigmoid",
    "silu",
    "swish",
    "tanh",
]
