from collections.abc import Callable
from typing import cast

import jax
import jax.numpy as jnp
import pytest
from jax import Array
from jax.typing import ArrayLike

from microannima import metrics
from microannima.losses import mean_absolute_error, mean_squared_error

Metric = Callable[[ArrayLike, ArrayLike], Array]

METRICS: list[tuple[str, Metric]] = [
    ("mean_squared_error", metrics.mean_squared_error),
    ("root_mean_squared_error", metrics.root_mean_squared_error),
    ("mean_absolute_error", metrics.mean_absolute_error),
]


def test_shared_metrics_are_the_existing_loss_functions() -> None:
    assert metrics.mean_squared_error is mean_squared_error
    assert metrics.mean_absolute_error is mean_absolute_error


def test_root_mean_squared_error_is_scalar_sqrt_of_shared_mse() -> None:
    predictions = jnp.array([[1.0, 2.0], [3.0, 6.0]])
    targets = jnp.array([[0.0, 2.0], [5.0, 2.0]])

    result = metrics.root_mean_squared_error(predictions, targets)
    expected = jnp.sqrt(mean_squared_error(predictions, targets))

    assert isinstance(result, Array)
    assert result.shape == ()
    assert bool(jnp.array_equal(result, expected))
    assert metrics.root_mean_squared_error(3.0, 1.0).shape == ()


@pytest.mark.parametrize(("name", "metric"), METRICS)
def test_metrics_require_exact_shapes_without_broadcasting(
    name: str, metric: Metric
) -> None:
    del name
    predictions = jnp.ones((2, 1))
    targets = jnp.ones((2,))

    with pytest.raises(ValueError, match="must have exactly the same shape"):
        metric(predictions, targets)

    with pytest.raises(ValueError, match="must have exactly the same shape"):
        jax.jit(metric)(predictions, targets)


@pytest.mark.parametrize(
    ("predictions", "targets"),
    [
        (jnp.array([True, False]), jnp.array([False, False])),
        (jnp.array([0, 2], dtype=jnp.int32), jnp.array([1, 0])),
        (
            jnp.array([0, 255], dtype=jnp.uint8),
            jnp.array([255, 0], dtype=jnp.uint8),
        ),
        (
            jnp.array([0.0, 2.0], dtype=jnp.float16),
            jnp.array([1.0, 0.0], dtype=jnp.float16),
        ),
    ],
)
def test_root_mean_squared_error_accepts_shared_real_numeric_dtypes(
    predictions: Array, targets: Array
) -> None:
    mse = mean_squared_error(predictions, targets)
    result = metrics.root_mean_squared_error(predictions, targets)

    assert result.dtype == mse.dtype
    assert bool(jnp.array_equal(result, jnp.sqrt(mse)))


@pytest.mark.parametrize(("name", "metric"), METRICS)
def test_metrics_reject_complex_and_non_numeric_inputs(
    name: str, metric: Metric
) -> None:
    complex_values = jnp.array([1 + 2j])

    with pytest.raises(TypeError, match="requires real numeric inputs"):
        metric(complex_values, complex_values)

    with pytest.raises(TypeError, match="requires real numeric inputs"):
        jax.jit(metric)(complex_values, complex_values)

    with pytest.raises(TypeError):
        metric(cast(ArrayLike, [name]), cast(ArrayLike, [name]))


@pytest.mark.parametrize(("name", "metric"), METRICS)
def test_metrics_reject_empty_inputs_eagerly_and_when_jitted(
    name: str, metric: Metric
) -> None:
    del name
    empty = jnp.empty((0, 3))

    with pytest.raises(ValueError, match="must contain at least one element"):
        metric(empty, empty)

    with pytest.raises(ValueError, match="must contain at least one element"):
        jax.jit(metric)(empty, empty)


@pytest.mark.parametrize(("name", "metric"), METRICS)
def test_metrics_propagate_non_finite_values(name: str, metric: Metric) -> None:
    del name

    assert bool(jnp.isnan(metric(jnp.array([jnp.nan]), jnp.array([0.0]))))
    assert bool(jnp.isinf(metric(jnp.array([jnp.inf]), jnp.array([0.0]))))


@pytest.mark.parametrize(("name", "metric"), METRICS)
def test_metrics_are_pure_and_do_not_mutate_array_like_inputs(
    name: str, metric: Metric
) -> None:
    del name
    predictions = [[1.0, 3.0], [5.0, 7.0]]
    targets = [[0.0, 1.0], [2.0, 3.0]]
    original_predictions = [row.copy() for row in predictions]
    original_targets = [row.copy() for row in targets]

    first = metric(cast(ArrayLike, predictions), cast(ArrayLike, targets))
    second = metric(cast(ArrayLike, predictions), cast(ArrayLike, targets))

    assert predictions == original_predictions
    assert targets == original_targets
    assert bool(jnp.array_equal(first, second))


@pytest.mark.parametrize(("name", "metric"), METRICS)
def test_metrics_support_jit_and_per_example_vmap(name: str, metric: Metric) -> None:
    del name
    predictions = jnp.array([[1.0, 3.0], [6.0, 10.0]])
    targets = jnp.array([[0.0, 1.0], [3.0, 6.0]])
    expected = metric(predictions, targets)

    jitted = jax.jit(metric)(predictions, targets)
    vmapped = jax.vmap(metric)(predictions, targets)

    assert bool(jnp.array_equal(jitted, expected))
    assert vmapped.shape == (2,)
    assert bool(
        jnp.array_equal(
            vmapped,
            jnp.array([metric(predictions[i], targets[i]) for i in range(2)]),
        )
    )
