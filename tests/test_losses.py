from collections.abc import Callable
from inspect import Parameter, signature
from typing import cast

import jax
import jax.numpy as jnp
import pytest
from jax import Array
from jax.typing import ArrayLike

from microannima import bce_with_logits, cross_entropy_with_logits, mae, mse

Loss = Callable[[ArrayLike, ArrayLike], Array]

LOSSES: list[tuple[str, Loss, float]] = [
    ("mse", mse, 5.25),
    ("mae", mae, 1.75),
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
    reference = jnp.mean(errors**2 if loss is mse else jnp.abs(errors))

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

    invalid = ["not-a-number"]
    with pytest.raises(TypeError):
        loss(
            cast(ArrayLike, cast(object, invalid)),
            cast(ArrayLike, cast(object, invalid)),
        )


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

    first = loss(
        cast(ArrayLike, cast(object, predictions)),
        cast(ArrayLike, cast(object, targets)),
    )
    second = loss(
        cast(ArrayLike, cast(object, predictions)),
        cast(ArrayLike, cast(object, targets)),
    )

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


def test_bce_with_logits_has_exact_scalar_api() -> None:
    loss_signature = signature(bce_with_logits)
    parameters = list(loss_signature.parameters.values())

    assert [
        (parameter.name, parameter.annotation, parameter.kind, parameter.default)
        for parameter in parameters
    ] == [
        ("logits", ArrayLike, Parameter.POSITIONAL_ONLY, Parameter.empty),
        ("targets", ArrayLike, Parameter.POSITIONAL_ONLY, Parameter.empty),
    ]
    assert loss_signature.return_annotation is Array

    result = bce_with_logits(0.0, 0.0)

    assert isinstance(result, Array)
    assert result.shape == ()
    with pytest.raises(TypeError, match="positional-only"):
        cast(Callable[..., Array], bce_with_logits)(logits=0.0, targets=0.0)


def test_bce_with_logits_matches_analytical_log_two_case() -> None:
    logits = jnp.zeros((2, 2), dtype=jnp.float32)
    targets = jnp.array([[False, True], [True, False]])

    result = bce_with_logits(logits, targets)

    assert bool(jnp.allclose(result, jnp.log(jnp.array(2.0))))


def test_bce_with_logits_means_all_vector_and_column_elements() -> None:
    logits = jnp.array([0.0, jnp.log(3.0)])
    targets = jnp.array([0.0, 1.0])
    expected = (jnp.log(2.0) + jnp.log(4.0 / 3.0)) / 2

    vector_result = bce_with_logits(logits, targets)
    column_result = bce_with_logits(logits[:, None], targets[:, None])

    assert vector_result.shape == ()
    assert column_result.shape == ()
    assert bool(jnp.allclose(vector_result, expected))
    assert bool(jnp.allclose(column_result, expected))


def test_bce_with_logits_requires_nonempty_exact_shapes() -> None:
    eager_and_compiled = (
        bce_with_logits,
        jax.jit(bce_with_logits),
    )

    for loss in eager_and_compiled:
        with pytest.raises(ValueError, match="must have exactly the same shape"):
            loss(jnp.ones((2, 1)), jnp.ones((2,)))
        with pytest.raises(ValueError, match="must contain at least one element"):
            loss(jnp.empty((0, 1)), jnp.empty((0, 1)))


@pytest.mark.parametrize(
    "targets",
    [
        jnp.array([False, True]),
        jnp.array([0, 1], dtype=jnp.int32),
        jnp.array([0.0, 1.0], dtype=jnp.float16),
    ],
)
def test_bce_with_logits_accepts_hard_target_dtypes(
    targets: Array,
) -> None:
    logits = jnp.array([-2, 2], dtype=jnp.int32)
    dtype = jnp.result_type(logits, targets, 0.0)
    promoted_logits = logits.astype(dtype)
    promoted_targets = targets.astype(dtype)
    expected = jnp.mean(
        jnp.logaddexp(jnp.asarray(0, dtype=dtype), promoted_logits)
        - promoted_targets * promoted_logits
    )

    result = bce_with_logits(logits, targets)

    assert result.dtype == dtype
    assert bool(jnp.allclose(result, expected))


@pytest.mark.parametrize(
    "targets",
    [
        jnp.array([0.0, 0.5]),
        jnp.array([-1, 1]),
        jnp.array([0, 2]),
        jnp.array([0.0, jnp.nan]),
        jnp.array([jnp.inf, 1.0]),
        jnp.array([0.0, -jnp.inf]),
    ],
)
def test_bce_with_logits_rejects_invalid_concrete_targets(
    targets: Array,
) -> None:
    with pytest.raises(ValueError, match="finite binary values 0 or 1"):
        bce_with_logits(jnp.zeros(2), targets)


@pytest.mark.parametrize(
    ("logits", "targets"),
    [
        (jnp.array([1 + 2j]), jnp.array([1.0])),
        (jnp.array([1.0]), jnp.array([1 + 2j])),
    ],
)
def test_bce_with_logits_rejects_complex_inputs(logits: Array, targets: Array) -> None:
    for loss in (
        bce_with_logits,
        jax.jit(bce_with_logits),
    ):
        with pytest.raises(TypeError, match="requires real numeric inputs"):
            loss(logits, targets)


def test_bce_with_logits_propagates_nonfinite_logits() -> None:
    logits = jnp.array([-jnp.inf, jnp.inf, jnp.nan])
    targets = jnp.array([1.0, 0.0, 1.0])

    for logit, target in zip(logits, targets, strict=True):
        result = bce_with_logits(logit, target)
        expected = jnp.logaddexp(0, logit) - target * logit

        assert bool(jnp.allclose(result, expected, equal_nan=True))


@pytest.mark.parametrize(
    ("targets", "expected_loss", "expected_gradient"),
    [
        (jnp.array([0.0, 1.0]), 0.0, jnp.array([0.0, 0.0])),
        (jnp.array([1.0, 0.0]), 1000.0, jnp.array([-0.5, 0.5])),
    ],
)
def test_bce_with_logits_is_stable_for_extreme_finite_logits(
    targets: Array, expected_loss: float, expected_gradient: Array
) -> None:
    logits = jnp.array([-1000.0, 1000.0])

    result, gradient = jax.value_and_grad(bce_with_logits)(logits, targets)

    assert bool(jnp.isfinite(result))
    assert bool(jnp.all(jnp.isfinite(gradient)))
    assert bool(jnp.allclose(result, expected_loss))
    assert bool(jnp.allclose(gradient, expected_gradient))


def test_bce_with_logits_is_deterministic_and_preserves_inputs() -> None:
    logits = [[-2.0, 0.0], [2.0, 4.0]]
    targets = [[0.0, 1.0], [1.0, 0.0]]
    original_logits = [row.copy() for row in logits]
    original_targets = [row.copy() for row in targets]

    first = bce_with_logits(
        cast(ArrayLike, cast(object, logits)),
        cast(ArrayLike, cast(object, targets)),
    )
    second = bce_with_logits(
        cast(ArrayLike, cast(object, logits)),
        cast(ArrayLike, cast(object, targets)),
    )

    assert logits == original_logits
    assert targets == original_targets
    assert bool(jnp.array_equal(first, second))


def test_bce_with_logits_supports_jit_vmap_and_autodiff() -> None:
    logits = jnp.array([[-2.0, 0.0], [1.0, 3.0]])
    targets = jnp.array([[0.0, 1.0], [1.0, 0.0]])
    eager = bce_with_logits(logits, targets)

    compiled = jax.jit(bce_with_logits)(logits, targets)
    vmapped = jax.vmap(bce_with_logits)(logits, targets)
    value, gradient = jax.jit(jax.value_and_grad(bce_with_logits))(logits, targets)
    expected_gradient = (jax.nn.sigmoid(logits) - targets) / logits.size

    assert bool(jnp.allclose(compiled, eager))
    assert vmapped.shape == (2,)
    assert bool(
        jnp.allclose(
            vmapped,
            jnp.array([bce_with_logits(logits[i], targets[i]) for i in range(2)]),
        )
    )
    assert bool(jnp.allclose(value, eager))
    assert gradient.shape == logits.shape
    assert bool(jnp.all(jnp.isfinite(gradient)))
    assert bool(jnp.allclose(gradient, expected_gradient))


def test_cross_entropy_with_logits_has_exact_scalar_api() -> None:
    loss_signature = signature(cross_entropy_with_logits)
    parameters = list(loss_signature.parameters.values())

    assert [
        (parameter.name, parameter.annotation, parameter.kind, parameter.default)
        for parameter in parameters
    ] == [
        ("logits", ArrayLike, Parameter.POSITIONAL_ONLY, Parameter.empty),
        ("targets", ArrayLike, Parameter.POSITIONAL_ONLY, Parameter.empty),
    ]
    assert loss_signature.return_annotation is Array

    result = cross_entropy_with_logits(jnp.zeros(3), jnp.array(0))

    assert isinstance(result, Array)
    assert result.shape == ()
    with pytest.raises(TypeError, match="positional-only"):
        cast(Callable[..., Array], cross_entropy_with_logits)(
            logits=jnp.zeros(3), targets=jnp.array(0)
        )


@pytest.mark.parametrize("classes", [2, 3, 7])
def test_cross_entropy_with_logits_zero_logits_equal_log_classes(
    classes: int,
) -> None:
    logits = jnp.zeros((4, classes))
    targets = jnp.arange(4) % classes

    result = cross_entropy_with_logits(logits, targets)

    assert bool(jnp.allclose(result, jnp.log(jnp.asarray(classes, dtype=result.dtype))))


def test_cross_entropy_with_logits_supports_single_and_batched_inputs() -> None:
    single_logits = jnp.array([jnp.log(3.0), 0.0, 0.0])
    single_target = jnp.array(0)
    batch_logits = jnp.array([[jnp.log(3.0), 0.0, 0.0], [0.0, jnp.log(3.0), 0.0]])
    batch_targets = jnp.array([0, 2])
    expected_single = jnp.log(5.0 / 3.0)
    expected_batch = (jnp.log(5.0 / 3.0) + jnp.log(5.0)) / 2

    single_result = cross_entropy_with_logits(single_logits, single_target)
    batch_result = cross_entropy_with_logits(batch_logits, batch_targets)

    assert single_result.shape == ()
    assert batch_result.shape == ()
    assert bool(jnp.allclose(single_result, expected_single))
    assert bool(jnp.allclose(batch_result, expected_batch))


@pytest.mark.parametrize(
    ("logits", "expected_dtype"),
    [
        (jnp.array([[True, False]]), jnp.float32),
        (jnp.array([[1, 0]], dtype=jnp.int32), jnp.float32),
        (jnp.array([[1, 0]], dtype=jnp.uint8), jnp.float32),
        (jnp.array([[1.0, 0.0]], dtype=jnp.float16), jnp.float16),
        (jnp.array([[1.0, 0.0]], dtype=jnp.float32), jnp.float32),
    ],
)
def test_cross_entropy_with_logits_uses_logits_numeric_conventions(
    logits: Array,
    expected_dtype: jnp.dtype,
) -> None:
    result = cross_entropy_with_logits(logits, jnp.array([0], dtype=jnp.uint32))

    assert result.dtype == expected_dtype
    assert bool(jnp.isfinite(result))


@pytest.mark.parametrize(
    ("logits", "targets", "message"),
    [
        (jnp.array(0.0), jnp.array(0), "at least one dimension"),
        (jnp.ones((2, 1)), jnp.array([0, 0]), "at least two classes"),
        (jnp.ones((2, 0)), jnp.array([0, 0]), "at least two classes"),
        (jnp.ones((2, 3)), jnp.array([[0], [1]]), "exactly match"),
        (jnp.empty((0, 3)), jnp.empty((0,), dtype=jnp.int32), "non-empty"),
    ],
)
def test_cross_entropy_with_logits_rejects_invalid_structures_eagerly_and_jitted(
    logits: Array,
    targets: Array,
    message: str,
) -> None:
    for loss in (cross_entropy_with_logits, jax.jit(cross_entropy_with_logits)):
        with pytest.raises(ValueError, match=message):
            loss(logits, targets)


@pytest.mark.parametrize(
    "targets",
    [
        jnp.array([False, True]),
        jnp.array([0.0, 1.0]),
        jnp.array([0 + 0j, 1 + 0j]),
    ],
)
def test_cross_entropy_with_logits_requires_integer_targets(
    targets: Array,
) -> None:
    logits = jnp.zeros((2, 3))

    for loss in (cross_entropy_with_logits, jax.jit(cross_entropy_with_logits)):
        with pytest.raises(TypeError, match="signed or unsigned integer"):
            loss(logits, targets)


def test_cross_entropy_with_logits_rejects_complex_logits() -> None:
    logits = jnp.array([[1 + 2j, 0, 0]])
    targets = jnp.array([0])

    for loss in (cross_entropy_with_logits, jax.jit(cross_entropy_with_logits)):
        with pytest.raises(TypeError, match="requires real logits"):
            loss(logits, targets)


@pytest.mark.parametrize(
    "targets",
    [
        jnp.array([-1, 0], dtype=jnp.int32),
        jnp.array([0, 3], dtype=jnp.int32),
        jnp.array([0, 3], dtype=jnp.uint32),
    ],
)
def test_cross_entropy_with_logits_rejects_out_of_range_concrete_targets(
    targets: Array,
) -> None:
    with pytest.raises(ValueError, match=r"must be in \[0, 3\)"):
        cross_entropy_with_logits(jnp.zeros((2, 3)), targets)


@pytest.mark.parametrize(
    ("targets", "expected_loss"),
    [
        (jnp.array([0, 1]), 0.0),
        (jnp.array([1, 0]), 2000.0),
    ],
)
def test_cross_entropy_with_logits_is_stable_for_extreme_finite_logits(
    targets: Array,
    expected_loss: float,
) -> None:
    logits = jnp.array([[1000.0, -1000.0], [-1000.0, 1000.0]])

    result, gradient = jax.value_and_grad(cross_entropy_with_logits)(logits, targets)

    assert bool(jnp.isfinite(result))
    assert bool(jnp.all(jnp.isfinite(gradient)))
    assert bool(jnp.allclose(result, expected_loss))


def test_cross_entropy_with_logits_has_analytical_gradient() -> None:
    logits = jnp.array([[1.0, 2.0, -1.0], [0.0, -2.0, 3.0]])
    targets = jnp.array([1, 2])
    expected_gradient = jax.nn.softmax(logits)
    expected_gradient = expected_gradient.at[jnp.arange(2), targets].add(-1.0) / 2

    gradient = jax.grad(cross_entropy_with_logits)(logits, targets)

    assert bool(jnp.allclose(gradient, expected_gradient))


def test_cross_entropy_with_logits_supports_jit_value_and_grad_and_vmap() -> None:
    logits = jnp.array([[1.0, 2.0, -1.0], [0.0, -2.0, 3.0]])
    targets = jnp.array([1, 2])
    eager = cross_entropy_with_logits(logits, targets)

    compiled = jax.jit(cross_entropy_with_logits)(logits, targets)
    value, gradient = jax.jit(jax.value_and_grad(cross_entropy_with_logits))(
        logits, targets
    )
    vmapped = jax.vmap(cross_entropy_with_logits)(logits, targets)
    expected_vmapped = jnp.array(
        [cross_entropy_with_logits(logits[i], targets[i]) for i in range(2)]
    )

    assert bool(jnp.allclose(compiled, eager))
    assert bool(jnp.allclose(value, eager))
    assert gradient.shape == logits.shape
    assert bool(jnp.all(jnp.isfinite(gradient)))
    assert vmapped.shape == (2,)
    assert bool(jnp.allclose(vmapped, expected_vmapped))


def test_cross_entropy_with_logits_is_deterministic_and_preserves_inputs() -> None:
    logits = [[1.0, 2.0, -1.0], [0.0, -2.0, 3.0]]
    targets = [1, 2]
    original_logits = [row.copy() for row in logits]
    original_targets = targets.copy()

    first = cross_entropy_with_logits(
        cast(ArrayLike, cast(object, logits)),
        cast(ArrayLike, cast(object, targets)),
    )
    second = cross_entropy_with_logits(
        cast(ArrayLike, cast(object, logits)),
        cast(ArrayLike, cast(object, targets)),
    )

    assert logits == original_logits
    assert targets == original_targets
    assert bool(jnp.array_equal(first, second))


def test_cross_entropy_with_logits_propagates_nonfinite_logits() -> None:
    result = cross_entropy_with_logits(jnp.array([[0.0, jnp.nan, 1.0]]), jnp.array([0]))

    assert bool(jnp.isnan(result))
