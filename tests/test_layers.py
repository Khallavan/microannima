from math import sqrt

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from microannima import dense, init_dense

_FLOAT32_DTYPE: np.dtype[np.float32] = np.dtype("float32")


def test_dense_applies_kernel_and_bias_to_last_dimension() -> None:
    inputs = jnp.array([[1, 2, 3], [4, 5, 6]])
    kernel = jnp.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
    bias = jnp.array([0.5, -0.5])

    result = dense(inputs, kernel, bias)

    assert result.shape == (2, 2)
    assert result.dtype == jnp.float32
    assert result.tolist() == [[4.5, -1.5], [10.5, -1.5]]


def test_dense_supports_leading_batch_dimensions_and_no_bias() -> None:
    inputs = jnp.arange(24, dtype=jnp.float32).reshape(2, 3, 4)
    kernel = jnp.arange(20, dtype=jnp.float32).reshape(4, 5)

    result = dense(inputs, kernel)

    assert result.shape == (2, 3, 5)
    assert bool(jnp.array_equal(result, jnp.matmul(inputs, kernel)))


@pytest.mark.parametrize(
    ("inputs", "kernel", "bias", "message"),
    [
        (1.0, jnp.ones((1, 2)), None, "at least one dimension"),
        (jnp.ones((2, 3)), jnp.ones((3,)), None, "kernel must have shape"),
        (
            jnp.ones((2, 3)),
            jnp.ones((4, 2)),
            None,
            "input feature dimension must match",
        ),
        (jnp.ones((2, 3)), jnp.ones((3, 2)), jnp.ones((1, 2)), "bias must have"),
        (jnp.ones((2, 3)), jnp.ones((3, 2)), jnp.ones((3,)), "bias must have"),
    ],
)
def test_dense_rejects_incompatible_shapes(
    inputs: jax.typing.ArrayLike,
    kernel: jax.typing.ArrayLike,
    bias: jax.typing.ArrayLike | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        dense(inputs, kernel, bias)


def test_dense_supports_jit_and_vmap() -> None:
    inputs = jnp.arange(12, dtype=jnp.float32).reshape(4, 3)
    kernel = jnp.arange(6, dtype=jnp.float32).reshape(3, 2)
    bias = jnp.array([0.25, -0.5])
    expected = dense(inputs, kernel, bias)

    jitted = jax.jit(dense)(inputs, kernel, bias)
    vmapped = jax.vmap(lambda row: dense(row, kernel, bias))(inputs)

    assert bool(jnp.array_equal(jitted, expected))
    assert bool(jnp.array_equal(vmapped, expected))


def test_dense_is_differentiable_over_inputs_kernel_and_bias() -> None:
    inputs = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    kernel = jnp.array([[2.0, 3.0], [4.0, 5.0]])
    bias = jnp.array([0.5, -0.5])

    input_gradient, kernel_gradient, bias_gradient = jax.grad(
        lambda x, weights, offsets: jnp.sum(dense(x, weights, offsets)),
        argnums=(0, 1, 2),
    )(inputs, kernel, bias)

    assert bool(jnp.array_equal(input_gradient, jnp.array([[5.0, 9.0], [5.0, 9.0]])))
    assert bool(jnp.array_equal(kernel_gradient, jnp.array([[4.0, 4.0], [6.0, 6.0]])))
    assert bool(jnp.array_equal(bias_gradient, jnp.array([2.0, 2.0])))


def test_init_dense_is_deterministic_and_uses_glorot_uniform() -> None:
    key = jax.random.key(7)

    first_kernel, first_bias = init_dense(key, 3, 5)
    second_kernel, second_bias = init_dense(key, 3, 5)
    limit = sqrt(6.0 / 8)

    assert first_kernel.shape == (3, 5)
    assert first_bias is not None
    assert second_bias is not None
    assert first_bias.shape == (5,)
    assert bool(jnp.array_equal(first_kernel, second_kernel))
    assert bool(jnp.array_equal(first_bias, second_bias))
    assert bool(jnp.all(jnp.abs(first_kernel) <= limit))
    assert bool(jnp.array_equal(first_bias, jnp.zeros(5)))


def test_init_dense_default_remains_float32_when_x64_is_enabled() -> None:
    with jax.enable_x64(True):
        first = init_dense(jax.random.key(7), 3, 5)
        second = init_dense(jax.random.key(7), 3, 5, dtype=_FLOAT32_DTYPE)

    assert first[0].dtype == _FLOAT32_DTYPE
    assert first[1] is not None
    assert first[1].dtype == _FLOAT32_DTYPE
    assert jax.tree.all(jax.tree.map(jnp.array_equal, first, second))


def test_init_dense_supports_explicit_dtype_and_no_bias() -> None:
    kernel, bias = init_dense(
        jax.random.key(11), 2, 4, use_bias=False, dtype=jnp.float16
    )

    assert kernel.shape == (2, 4)
    assert kernel.dtype == jnp.float16
    assert bias is None


@pytest.mark.parametrize(
    ("in_features", "out_features", "message"),
    [
        (0, 2, "in_features must be a positive integer"),
        (2, -1, "out_features must be a positive integer"),
        (True, 2, "in_features must be a positive integer"),
    ],
)
def test_init_dense_rejects_invalid_dimensions(
    in_features: int, out_features: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        init_dense(jax.random.key(0), in_features, out_features)


def test_init_dense_rejects_non_floating_dtype() -> None:
    with pytest.raises(TypeError, match="real floating-point dtype"):
        init_dense(jax.random.key(0), 2, 3, dtype=jnp.int32)
