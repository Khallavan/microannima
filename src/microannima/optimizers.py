"""Functional optimizers provided by MicroANNima."""

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array, core
from jax.typing import ArrayLike

type PyTree = Any


def _real_floating_scalar(value: ArrayLike, name: str, operation: str) -> Array:
    scalar = jnp.asarray(value)
    if scalar.ndim != 0:
        raise ValueError(
            f"{operation} {name} must be a scalar, got shape {scalar.shape}"
        )
    if not jnp.issubdtype(scalar.dtype, jnp.floating):
        raise TypeError(
            f"{operation} {name} must be real floating-point, got dtype {scalar.dtype}"
        )
    return scalar


def _real_floating_leaf(value: ArrayLike, name: str, operation: str) -> Array:
    array = jnp.asarray(value)
    if not jnp.issubdtype(array.dtype, jnp.floating):
        raise TypeError(
            f"{operation} {name} must contain real floating-point leaves, "
            + f"got dtype {array.dtype}"
        )
    return array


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

    rate = _real_floating_scalar(learning_rate, "learning_rate", "sgd")
    if not isinstance(rate, core.Tracer) and (
        not bool(jnp.isfinite(rate)) or bool(rate <= 0)
    ):
        raise ValueError("sgd learning_rate must be positive and finite")

    def update(parameter: ArrayLike, gradient: ArrayLike) -> Array:
        parameter_value = _real_floating_leaf(parameter, "parameters", "sgd")
        gradient_value = _real_floating_leaf(gradient, "gradients", "sgd")
        if parameter_value.shape != gradient_value.shape:
            raise ValueError(
                "sgd corresponding leaves must have exactly the same shape, "
                + f"got {parameter_value.shape} and {gradient_value.shape}"
            )
        return parameter_value - rate * gradient_value

    return jax.tree.map(update, parameters, gradients)


def init_momentum_sgd(parameters: PyTree, /) -> PyTree:
    """Return a zero velocity pytree matching floating-point parameters."""

    def initialize(parameter: ArrayLike) -> Array:
        parameter_value = _real_floating_leaf(
            parameter, "parameters", "init_momentum_sgd"
        )
        return jnp.zeros_like(parameter_value)

    return jax.tree.map(initialize, parameters)


def momentum_sgd(
    parameters: PyTree,
    gradients: PyTree,
    state: PyTree,
    learning_rate: ArrayLike,
    momentum: ArrayLike,
    /,
) -> tuple[PyTree, PyTree]:
    """Return parameters and velocity after one classical momentum SGD update.

    Parameters, gradients, and state must have identical pytree structures and
    corresponding real floating-point leaves with exactly matching shapes. Scalar
    hyperparameter shape and dtype checks run while tracing; finite value ranges
    remain caller preconditions for dynamically traced values.
    """
    structure = jax.tree.structure(parameters)
    if structure != jax.tree.structure(gradients) or structure != jax.tree.structure(
        state
    ):
        raise ValueError(
            "momentum_sgd parameters, gradients, and state must have identical "
            + "pytree structures"
        )

    rate = _real_floating_scalar(learning_rate, "learning_rate", "momentum_sgd")
    momentum_value = _real_floating_scalar(momentum, "momentum", "momentum_sgd")
    if not isinstance(rate, core.Tracer) and (
        not bool(jnp.isfinite(rate)) or bool(rate <= 0)
    ):
        raise ValueError("momentum_sgd learning_rate must be positive and finite")
    if not isinstance(momentum_value, core.Tracer) and (
        not bool(jnp.isfinite(momentum_value))
        or bool(momentum_value < 0)
        or bool(momentum_value >= 1)
    ):
        raise ValueError("momentum_sgd momentum must be finite and in [0, 1)")

    def update_state(
        parameter: ArrayLike, gradient: ArrayLike, velocity: ArrayLike
    ) -> Array:
        parameter_value = _real_floating_leaf(parameter, "parameters", "momentum_sgd")
        gradient_value = _real_floating_leaf(gradient, "gradients", "momentum_sgd")
        velocity_value = _real_floating_leaf(velocity, "state", "momentum_sgd")
        if not (parameter_value.shape == gradient_value.shape == velocity_value.shape):
            raise ValueError(
                "momentum_sgd corresponding parameter, gradient, and state leaves "
                + "must have exactly the same shape, got "
                + f"{parameter_value.shape}, {gradient_value.shape}, and "
                + f"{velocity_value.shape}"
            )
        return momentum_value * velocity_value + gradient_value

    updated_state = jax.tree.map(update_state, parameters, gradients, state)
    updated_parameters = jax.tree.map(
        lambda parameter, velocity: parameter - rate * velocity,
        parameters,
        updated_state,
    )
    return updated_parameters, updated_state


__all__ = ["init_momentum_sgd", "momentum_sgd", "sgd"]
