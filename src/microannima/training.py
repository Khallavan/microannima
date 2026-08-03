"""Pure training operations provided by MicroANNima."""

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from microannima import optimizers

type PyTree = Any


def evaluate(
    parameters: PyTree,
    batches: Iterable[tuple[ArrayLike, ArrayLike]],
    model: Callable[[ArrayLike, PyTree], Array],
    metrics: Mapping[str, Callable[[ArrayLike, ArrayLike], Array]],
    /,
) -> dict[str, Array]:
    """Return sample-weighted metric means over a batch iterable.

    Each batch must unpack as ``(features, targets)``. Its positive sample count
    is taken from target axis zero before the batch is delegated once to
    :func:`evaluate_step`. Metric results must convert to scalar JAX arrays and
    represent batch means; batches are consumed once and weighted by sample count.

    Empty iterables, scalar targets, zero-sized target batches, and non-scalar
    metric results raise ``ValueError``. Other conversion and callable failures
    propagate unchanged. Non-finite values are preserved by normal JAX arithmetic.
    This iterable orchestration is intentionally a Python boundary outside
    ``jax.jit``; use :func:`evaluate_step` for JIT-compatible one-batch execution.
    """
    weighted_totals: dict[str, Array] = {}
    total_sample_count = 0

    for batch in batches:
        features, targets = batch
        target_array = jnp.asarray(targets)
        if target_array.ndim == 0:
            raise ValueError("evaluation targets must have a leading sample axis")
        batch_sample_count = target_array.shape[0]
        if batch_sample_count == 0:
            raise ValueError("evaluation batches must contain at least one sample")

        batch_metrics = evaluate_step(parameters, features, targets, model, metrics)
        for name, value in batch_metrics.items():
            scalar_value = jnp.asarray(value)
            if scalar_value.ndim != 0:
                raise ValueError("evaluation metrics must return scalar batch means")
            weighted_value = scalar_value * batch_sample_count
            weighted_totals[name] = weighted_totals.get(name, 0) + weighted_value

        total_sample_count += batch_sample_count

    if total_sample_count == 0:
        raise ValueError("evaluation requires at least one batch")

    return {
        name: weighted_total / total_sample_count
        for name, weighted_total in weighted_totals.items()
    }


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


__all__ = ["evaluate", "evaluate_step", "predict_step", "train_step"]
