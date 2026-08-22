from collections.abc import Callable
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from microannima import DenseConfig, identity, init_dense, init_mlp, mlp, relu

Activation = Callable[[jax.typing.ArrayLike], Array]
_FLOAT32_DTYPE: np.dtype[np.float32] = np.dtype("float32")


def test_init_mlp_returns_explicit_deterministic_parameter_tree() -> None:
    key = jax.random.key(7)
    layers = (DenseConfig(4, relu), DenseConfig(2, identity, use_bias=False))

    first = init_mlp(key, 3, layers)
    second = init_mlp(key, 3, layers)
    expected_keys = jax.random.split(key, 2)
    expected = (
        init_dense(expected_keys[0], 3, 4),
        init_dense(expected_keys[1], 4, 2, use_bias=False),
    )

    assert isinstance(first, tuple)
    assert jax.tree.all(jax.tree.map(jnp.array_equal, first, second))
    assert jax.tree.all(jax.tree.map(jnp.array_equal, first, expected))
    assert first[0][0].shape == (3, 4)
    assert first[0][1] is not None
    assert first[0][1].shape == (4,)
    assert first[1][0].shape == (4, 2)
    assert first[1][1] is None


def test_init_mlp_default_remains_float32_when_x64_is_enabled() -> None:
    layers = (DenseConfig(4, relu), DenseConfig(2, use_bias=False))
    with jax.enable_x64(True):
        first = init_mlp(jax.random.key(7), 3, layers)
        second = init_mlp(jax.random.key(7), 3, layers, dtype=_FLOAT32_DTYPE)

    assert all(array.dtype == _FLOAT32_DTYPE for array in jax.tree.leaves(first))
    assert jax.tree.all(jax.tree.map(jnp.array_equal, first, second))


def test_mlp_applies_each_activation_immediately_after_its_dense_layer() -> None:
    layers = (DenseConfig(2, relu), DenseConfig(1))
    parameters = (
        (jnp.array([[1.0, -1.0], [-1.0, 1.0]]), jnp.zeros(2)),
        (jnp.ones((2, 1)), jnp.array([0.5])),
    )
    inputs = jnp.array([[2.0, 1.0], [1.0, 3.0]])

    result = mlp(inputs, parameters, layers)

    assert result.shape == (2, 1)
    assert result.tolist() == [[1.5], [2.5]]


def test_empty_and_single_layer_models_have_explicit_behavior() -> None:
    inputs = jnp.array([[-1.0, 2.0]])

    assert init_mlp(jax.random.key(0), 2, ()) == ()
    assert jnp.array_equal(mlp(inputs, (), ()), jnp.asarray(inputs))

    layers = (DenseConfig(1, relu, use_bias=False),)
    parameters = ((jnp.array([[1.0], [-2.0]]), None),)
    assert mlp(inputs, parameters, layers).tolist() == [[0.0]]


def test_mlp_supports_jit_vmap_and_autodiff() -> None:
    layers = (DenseConfig(3, relu), DenseConfig(1))
    parameters = init_mlp(jax.random.key(11), 2, layers)
    inputs = jnp.array([[-1.0, 2.0], [3.0, 0.5]])

    def apply(params: tuple[tuple[Array, Array | None], ...], values: Array) -> Array:
        return mlp(values, params, layers)

    expected = apply(parameters, inputs)

    jitted = jax.jit(apply)(parameters, inputs)
    vmapped = jax.vmap(lambda row: apply(parameters, row))(inputs)
    gradients = jax.grad(lambda params: jnp.sum(apply(params, inputs)))(parameters)

    assert jnp.allclose(jitted, expected)
    assert jnp.allclose(vmapped, expected)
    assert jax.tree.structure(gradients) == jax.tree.structure(parameters)
    assert jax.tree.all(
        jax.tree.map(lambda value: bool(jnp.all(jnp.isfinite(value))), gradients)
    )


@pytest.mark.parametrize(
    ("in_features", "layers", "message"),
    [
        (0, (), "in_features must be a positive integer"),
        (2, (DenseConfig(0),), "out_features must be a positive integer"),
        (
            2,
            (DenseConfig(1, cast(Activation, None)),),
            "activation must be callable",
        ),
        (2, (DenseConfig(1, use_bias=cast(bool, 1)),), "use_bias must be a boolean"),
    ],
)
def test_init_mlp_rejects_invalid_configuration(
    in_features: int, layers: tuple[DenseConfig, ...], message: str
) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        init_mlp(jax.random.key(0), in_features, layers)


def test_init_mlp_rejects_non_floating_dtype() -> None:
    with pytest.raises(TypeError, match="real floating-point dtype"):
        init_mlp(jax.random.key(0), 2, (DenseConfig(1),), dtype=jnp.int32)


@pytest.mark.parametrize(
    ("parameters", "layers", "message"),
    [
        ((), (DenseConfig(2),), "same number of entries"),
        (((jnp.ones((2, 3)), jnp.zeros(3)),), (DenseConfig(2),), "out_features"),
        (((jnp.ones((2, 2)), None),), (DenseConfig(2),), "requires a bias"),
        (
            ((jnp.ones((2, 2)), jnp.zeros(2)),),
            (DenseConfig(2, use_bias=False),),
            "does not use a bias",
        ),
        (
            (cast(tuple[Array, Array | None], (jnp.ones((2, 2)),)),),
            (DenseConfig(2),),
            "pair",
        ),
    ],
)
def test_mlp_rejects_parameter_tree_mismatches(
    parameters: tuple[tuple[Array, Array | None], ...],
    layers: tuple[DenseConfig, ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        mlp(jnp.ones((1, 2)), parameters, layers)


def test_mlp_delegates_input_and_feature_chain_validation_to_dense() -> None:
    layers = (DenseConfig(2), DenseConfig(1))
    parameters = (
        (jnp.ones((3, 2)), jnp.zeros(2)),
        (jnp.ones((3, 1)), jnp.zeros(1)),
    )

    with pytest.raises(ValueError, match="input feature dimension must match"):
        mlp(jnp.ones((1, 4)), parameters, layers)

    with pytest.raises(ValueError, match="input feature dimension must match"):
        mlp(jnp.ones((1, 3)), parameters, layers)

    with pytest.raises(ValueError, match="at least one dimension"):
        mlp(1.0, parameters, layers)
