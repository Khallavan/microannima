from collections.abc import Callable
from typing import cast

import jax
import jax.numpy as jnp
import pytest
from jax import Array
from jax.typing import ArrayLike

from microannima import mean_absolute_error, mean_squared_error

Loss = Callable[[ArrayLike, ArrayLike], Array]

LOSSES: list[tuple[str, Loss, float]] = [
    ("mean_squared_error", mean_squared_error, 5.25),
    ("mean_absolute_error", mean_absolute_error, 1.75),
]


@pytest.mark.parametrize(("name", "loss", "expected"), LOSSES)
def test_losses_reduce_every_element_to_a_scalar(
    name: str, loss: Loss, expected: float
) -> None:
    del name
    predictions = jnp.array([[1.0, 2.0], [3.0, 6.0]])
    targets = jnp.array([[0.0, 2.0], [5.0, 2.0]])

    result = loss(predictions, targets)

    assert isinstance(result, Array)
    assert result.shape == ()
    assert float(result) == expected
    assert loss(3.0, 1.0).shape == ()


@pytest.mark.parametrize(("name", "loss", "expected"), LOSSES)
def test_losses_require_exact_shapes_without_broadcasting(
    name: str, loss: Loss, expected: float
) -> None:
    del name, expected
    predictions = jnp.ones((2, 1))
    targets = jnp.ones((2,))

    with pytest.raises(ValueError, match="must have exactly the same shape"):
        loss(predictions, targets)

    with pytest.raises(ValueError, match="must have exactly the same shape"):
        jax.jit(loss)(predictions, targets)


@pytest.mark.parametrize(("name", "loss", "expected"), LOSSES)
@pytest.mark.parametrize(
    ("predictions", "targets", "expected_dtype"),
    [
        (jnp.array([True, False]), jnp.array([False, False]), jnp.float32),
        (jnp.array([0, 2], dtype=jnp.int32), jnp.array([1, 0]), jnp.float32),
        (
            jnp.array([0, 255], dtype=jnp.uint8),
            jnp.array([255, 0], dtype=jnp.uint8),
            jnp.float32,
        ),
        (
            jnp.array([0.0, 2.0], dtype=jnp.float16),
            jnp.array([1.0, 0.0], dtype=jnp.float16),
            jnp.float16,
        ),
    ],
)
def test_losses_accept_real_numeric_inputs_with_jax_dtype_promotion(
    name: str,
    loss: Loss,
    expected: float,
    predictions: Array,
    targets: Array,
    expected_dtype: jnp.dtype,
) -> None:
    del name, expected
    result = loss(predictions, targets)
    promoted_dtype = jnp.result_type(predictions, targets, 0.0)
    promoted_predictions = predictions.astype(promoted_dtype)
    promoted_targets = targets.astype(promoted_dtype)
    errors = promoted_predictions - promoted_targets
    reference = jnp.mean(errors**2 if loss is mean_squared_error else jnp.abs(errors))

    assert result.dtype == expected_dtype
    assert bool(jnp.allclose(result, reference))


@pytest.mark.parametrize(("name", "loss", "expected"), LOSSES)
def test_losses_reject_complex_and_non_numeric_inputs(
    name: str, loss: Loss, expected: float
) -> None:
    del expected
    complex_values = jnp.array([1 + 2j])

    with pytest.raises(TypeError, match=rf"{name} requires real numeric inputs"):
        loss(complex_values, complex_values)

    with pytest.raises(TypeError, match=rf"{name} requires real numeric inputs"):
        jax.jit(loss)(complex_values, complex_values)

    with pytest.raises(TypeError):
        loss(cast(ArrayLike, ["not-a-number"]), cast(ArrayLike, ["not-a-number"]))


@pytest.mark.parametrize(("name", "loss", "expected"), LOSSES)
def test_losses_reject_empty_inputs_eagerly_and_when_jitted(
    name: str, loss: Loss, expected: float
) -> None:
    del name, expected
    empty = jnp.empty((0, 3))

    with pytest.raises(ValueError, match="must contain at least one element"):
        loss(empty, empty)

    with pytest.raises(ValueError, match="must contain at least one element"):
        jax.jit(loss)(empty, empty)


@pytest.mark.parametrize(("name", "loss", "expected"), LOSSES)
def test_losses_are_pure_and_do_not_mutate_array_like_inputs(
    name: str, loss: Loss, expected: float
) -> None:
    del name, expected
    predictions = [[1.0, 3.0], [5.0, 7.0]]
    targets = [[0.0, 1.0], [2.0, 3.0]]
    original_predictions = [row.copy() for row in predictions]
    original_targets = [row.copy() for row in targets]

    first = loss(cast(ArrayLike, predictions), cast(ArrayLike, targets))
    second = loss(cast(ArrayLike, predictions), cast(ArrayLike, targets))

    assert predictions == original_predictions
    assert targets == original_targets
    assert bool(jnp.array_equal(first, second))


@pytest.mark.parametrize(("name", "loss", "expected"), LOSSES)
def test_losses_support_jit_vmap_and_autodiff(
    name: str, loss: Loss, expected: float
) -> None:
    del name, expected
    predictions = jnp.array([[1.0, 3.0], [6.0, 10.0]])
    targets = jnp.array([[0.0, 1.0], [3.0, 6.0]])
    expected_value = loss(predictions, targets)

    jitted = jax.jit(loss)(predictions, targets)
    vmapped = jax.vmap(loss)(predictions, targets)
    prediction_gradient, target_gradient = jax.jit(jax.grad(loss, argnums=(0, 1)))(
        predictions, targets
    )

    assert bool(jnp.array_equal(jitted, expected_value))
    assert vmapped.shape == (2,)
    assert bool(
        jnp.array_equal(
            vmapped,
            jnp.array([loss(predictions[i], targets[i]) for i in range(2)]),
        )
    )
    assert prediction_gradient.shape == predictions.shape
    assert target_gradient.shape == targets.shape
    assert bool(jnp.all(jnp.isfinite(prediction_gradient)))
    assert bool(jnp.array_equal(target_gradient, -prediction_gradient))
