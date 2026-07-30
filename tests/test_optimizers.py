import jax
import jax.numpy as jnp
import pytest
from jax import Array
from jax.typing import ArrayLike

from microannima import optimizers


def test_sgd_updates_matching_parameter_and_gradient_pytrees() -> None:
    parameters = {
        "layer": (
            jnp.array([1.0, -2.0]),
            {"bias": jnp.array(0.5), "unused": None},
        )
    }
    gradients = {
        "layer": (
            jnp.array([0.25, -0.5]),
            {"bias": jnp.array(2.0), "unused": None},
        )
    }

    updated = optimizers.sgd(parameters, gradients, 0.1)

    assert jax.tree.structure(updated) == jax.tree.structure(parameters)
    assert updated["layer"][1]["unused"] is None
    assert bool(jnp.allclose(updated["layer"][0], jnp.array([0.975, -1.95])))
    assert bool(jnp.allclose(updated["layer"][1]["bias"], jnp.array(0.3)))
    assert optimizers.sgd((), (), 0.1) == ()


@pytest.mark.parametrize(
    ("parameters", "gradients"),
    [
        ({"weight": jnp.ones(2)}, {"bias": jnp.ones(2)}),
        ((jnp.ones(2),), [jnp.ones(2)]),
        ((jnp.ones(2), None), (jnp.ones(2), jnp.zeros(()))),
    ],
)
def test_sgd_requires_identical_pytree_structures(
    parameters: object, gradients: object
) -> None:
    with pytest.raises(ValueError, match="identical pytree structures"):
        optimizers.sgd(parameters, gradients, 0.1)

    with pytest.raises(ValueError, match="identical pytree structures"):
        jax.jit(optimizers.sgd)(parameters, gradients, 0.1)


def test_sgd_requires_exact_corresponding_leaf_shapes() -> None:
    parameters = {"weight": jnp.ones((2, 1))}
    gradients = {"weight": jnp.ones((2,))}

    with pytest.raises(
        ValueError, match="corresponding leaves must have exactly the same shape"
    ):
        optimizers.sgd(parameters, gradients, 0.1)

    with pytest.raises(
        ValueError, match="corresponding leaves must have exactly the same shape"
    ):
        jax.jit(optimizers.sgd)(parameters, gradients, 0.1)


@pytest.mark.parametrize(
    ("parameters", "gradients", "message"),
    [
        (jnp.array([1], dtype=jnp.int32), jnp.array([1.0]), "parameters"),
        (jnp.array([True]), jnp.array([1.0]), "parameters"),
        (jnp.array([1 + 2j]), jnp.array([1.0]), "parameters"),
        (jnp.array([1.0]), jnp.array([1], dtype=jnp.int32), "gradients"),
        (jnp.array([1.0]), jnp.array([True]), "gradients"),
        (jnp.array([1.0]), jnp.array([1 + 2j]), "gradients"),
    ],
)
def test_sgd_requires_real_floating_parameter_and_gradient_leaves(
    parameters: Array, gradients: Array, message: str
) -> None:
    with pytest.raises(
        TypeError, match=rf"{message} must contain real floating-point leaves"
    ):
        optimizers.sgd(parameters, gradients, 0.1)

    with pytest.raises(
        TypeError, match=rf"{message} must contain real floating-point leaves"
    ):
        jax.jit(optimizers.sgd)(parameters, gradients, 0.1)


@pytest.mark.parametrize(
    "learning_rate",
    [True, 1, 1 + 0j, jnp.array(1, dtype=jnp.int32), jnp.array(1 + 0j)],
)
def test_sgd_requires_a_real_floating_learning_rate_dtype(
    learning_rate: ArrayLike,
) -> None:
    with pytest.raises(TypeError, match="learning_rate must be real floating-point"):
        optimizers.sgd(jnp.array([1.0]), jnp.array([1.0]), learning_rate)


def test_sgd_requires_a_scalar_learning_rate() -> None:
    learning_rate = jnp.array([0.1])

    with pytest.raises(ValueError, match="learning_rate must be a scalar"):
        optimizers.sgd(jnp.array([1.0]), jnp.array([1.0]), learning_rate)

    with pytest.raises(ValueError, match="learning_rate must be a scalar"):
        jax.jit(optimizers.sgd)(jnp.array([1.0]), jnp.array([1.0]), learning_rate)


@pytest.mark.parametrize("learning_rate", [0.0, -0.1, jnp.inf, -jnp.inf, jnp.nan])
def test_sgd_rejects_non_positive_or_non_finite_concrete_learning_rates(
    learning_rate: ArrayLike,
) -> None:
    with pytest.raises(ValueError, match="learning_rate must be positive and finite"):
        optimizers.sgd(jnp.array([1.0]), jnp.array([1.0]), learning_rate)


def test_sgd_uses_native_jax_mixed_dtype_promotion() -> None:
    parameters = (
        jnp.array([1.0], dtype=jnp.float16),
        jnp.array([2.0], dtype=jnp.float32),
    )
    gradients = (
        jnp.array([0.5], dtype=jnp.float32),
        jnp.array([0.25], dtype=jnp.float16),
    )
    learning_rate = jnp.array(0.1, dtype=jnp.float16)

    updated = optimizers.sgd(parameters, gradients, learning_rate)
    expected = jax.tree.map(
        lambda parameter, gradient: parameter - learning_rate * gradient,
        parameters,
        gradients,
    )

    assert jax.tree.all(jax.tree.map(jnp.array_equal, updated, expected))
    assert updated[0].dtype == jnp.float32
    assert updated[1].dtype == jnp.float32


def test_sgd_is_pure_and_propagates_non_finite_values() -> None:
    parameters = {"weight": jnp.array([1.0, jnp.inf, jnp.nan])}
    gradients = {"weight": jnp.array([0.5, 1.0, 1.0])}
    original_parameters = jax.tree.map(jnp.copy, parameters)
    original_gradients = jax.tree.map(jnp.copy, gradients)

    first = optimizers.sgd(parameters, gradients, 0.1)
    second = optimizers.sgd(parameters, gradients, 0.1)

    assert jax.tree.all(
        jax.tree.map(
            lambda value, original: jnp.array_equal(value, original, equal_nan=True),
            parameters,
            original_parameters,
        )
    )
    assert jax.tree.all(jax.tree.map(jnp.array_equal, gradients, original_gradients))
    assert bool(jnp.array_equal(first["weight"], second["weight"], equal_nan=True))
    assert bool(jnp.isinf(first["weight"][1]))
    assert bool(jnp.isnan(first["weight"][2]))


def test_sgd_supports_jit_and_autodiff_with_traced_learning_rates() -> None:
    parameters = {"weight": jnp.array([1.0, -2.0])}
    gradients = {"weight": jnp.array([0.25, -0.5])}

    expected = optimizers.sgd(parameters, gradients, 0.1)
    jitted = jax.jit(optimizers.sgd)(parameters, gradients, jnp.array(0.1))

    def total(
        parameter_values: dict[str, Array],
        gradient_values: dict[str, Array],
        learning_rate: Array,
    ) -> Array:
        updated = optimizers.sgd(parameter_values, gradient_values, learning_rate)
        return jnp.sum(updated["weight"])

    parameter_derivative, gradient_derivative, learning_rate_derivative = jax.grad(
        total, argnums=(0, 1, 2)
    )(parameters, gradients, jnp.array(0.1))

    assert jax.tree.all(jax.tree.map(jnp.array_equal, jitted, expected))
    assert bool(jnp.array_equal(parameter_derivative["weight"], jnp.ones(2)))
    assert bool(jnp.allclose(gradient_derivative["weight"], jnp.full(2, -0.1)))
    assert bool(
        jnp.allclose(
            learning_rate_derivative,
            -jnp.sum(gradients["weight"]),
        )
    )
