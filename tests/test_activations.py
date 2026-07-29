from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import pytest
from jax import Array

from microannima import gelu, identity, linear, relu, sigmoid, silu, swish, tanh

Activation = Callable[[jax.typing.ArrayLike], Array]

ACTIVATIONS: list[tuple[str, Activation, Activation]] = [
    ("identity", identity, jnp.asarray),
    ("sigmoid", sigmoid, jax.nn.sigmoid),
    ("tanh", tanh, jnp.tanh),
    ("relu", relu, jax.nn.relu),
    ("gelu", gelu, jax.nn.gelu),
    ("silu", silu, jax.nn.silu),
]


@pytest.mark.parametrize(("name", "activation", "reference"), ACTIVATIONS)
def test_activations_match_jax_references(
    name: str, activation: Activation, reference: Activation
) -> None:
    del name
    values = jnp.array([-100.0, -20.0, -2.0, -0.25, 0.0, 0.25, 2.0, 20.0, 100.0])

    assert bool(
        jnp.allclose(
            activation(values), reference(values), rtol=1e-6, atol=1e-7, equal_nan=True
        )
    )


def test_gelu_exact_matches_jax_reference() -> None:
    values = jnp.array([-20.0, -5.0, -1.0, 0.0, 1.0, 5.0, 20.0])

    result = gelu(values, approximate=False)
    expected = jax.nn.gelu(values, approximate=False)

    assert bool(jnp.allclose(result, expected, rtol=1e-6, atol=1e-7, equal_nan=True))


@pytest.mark.parametrize(("name", "activation", "reference"), ACTIVATIONS)
def test_activations_preserve_shape_and_handle_scalars_empty_and_integers(
    name: str, activation: Activation, reference: Activation
) -> None:
    del name
    scalar_result = activation(0)
    empty_result = activation(jnp.empty((0, 3)))
    integer_values = jnp.array([[-2, 0, 2]])

    assert isinstance(scalar_result, Array)
    assert scalar_result.shape == ()
    assert empty_result.shape == (0, 3)
    assert activation(integer_values).shape == integer_values.shape
    assert bool(
        jnp.allclose(
            activation(integer_values),
            reference(integer_values.astype(jnp.float32)),
            rtol=1e-6,
            atol=1e-7,
        )
    )


@pytest.mark.parametrize(("name", "activation", "reference"), ACTIVATIONS)
def test_activations_handle_nonfinite_and_extreme_real_inputs(
    name: str, activation: Activation, reference: Activation
) -> None:
    del name
    values = jnp.array([-jnp.inf, -1000.0, 0.0, 1000.0, jnp.inf, jnp.nan])

    assert bool(
        jnp.allclose(
            activation(values), reference(values), rtol=1e-6, atol=1e-7, equal_nan=True
        )
    )


@pytest.mark.parametrize(("name", "activation", "reference"), ACTIVATIONS)
def test_activations_support_jit_and_vmap(
    name: str, activation: Activation, reference: Activation
) -> None:
    del name, reference
    values = jnp.array([[-3.0, 0.0], [1.5, 8.0]])

    jitted = jax.jit(activation)(values)
    vmapped = jax.vmap(activation)(values)

    assert bool(jnp.allclose(jitted, activation(values), rtol=1e-6, atol=1e-7))
    assert bool(jnp.allclose(vmapped, activation(values), rtol=1e-6, atol=1e-7))


def test_gelu_mode_is_dynamically_jit_compatible() -> None:
    values = jnp.array([-2.0, 0.0, 2.0])
    compiled = jax.jit(gelu)

    assert bool(
        jnp.allclose(
            compiled(values, approximate=False),
            gelu(values, approximate=False),
            rtol=1e-6,
            atol=1e-7,
        )
    )


@pytest.mark.parametrize(("name", "activation", "reference"), ACTIVATIONS)
def test_activations_reject_complex_inputs_eagerly_and_when_jitted(
    name: str, activation: Activation, reference: Activation
) -> None:
    del reference
    values = jnp.array([1 + 2j])

    with pytest.raises(TypeError, match=rf"{name} requires real-valued input"):
        activation(values)

    with pytest.raises(TypeError, match=rf"{name} requires real-valued input"):
        jax.jit(activation)(values)


def test_activation_aliases_are_the_same_public_functions() -> None:
    assert linear is identity
    assert swish is silu


def test_sigmoid_and_silu_accept_unsigned_integer_inputs() -> None:
    values = jnp.array([0, 1, 2, 255], dtype=jnp.uint8)
    reference_values = values.astype(jnp.float32)

    for activation, reference in (
        (sigmoid, jax.nn.sigmoid),
        (silu, jax.nn.silu),
        (swish, jax.nn.swish),
    ):
        assert bool(jnp.allclose(activation(values), reference(reference_values)))


def test_identity_and_relu_gradients_use_expected_piecewise_values() -> None:
    values = jnp.array([-1.0, 0.0, 1.0])

    assert float(jax.grad(identity)(0.0)) == 1.0
    assert jax.vmap(jax.grad(relu))(values).tolist() == [0.0, 0.0, 1.0]


def test_sigmoid_tanh_and_silu_gradients_match_derivative_identities() -> None:
    values = jnp.array([-3.0, -0.5, 0.0, 0.5, 3.0])
    sigmoid_outputs = sigmoid(values)
    tanh_outputs = tanh(values)

    assert bool(
        jnp.allclose(
            jax.vmap(jax.grad(sigmoid))(values),
            sigmoid_outputs * (1 - sigmoid_outputs),
            rtol=1e-6,
            atol=1e-7,
        )
    )
    assert bool(
        jnp.allclose(
            jax.vmap(jax.grad(tanh))(values),
            1 - tanh_outputs**2,
            rtol=1e-6,
            atol=1e-7,
        )
    )
    assert bool(
        jnp.allclose(
            jax.vmap(jax.grad(silu))(values),
            sigmoid_outputs + values * sigmoid_outputs * (1 - sigmoid_outputs),
            rtol=1e-6,
            atol=1e-7,
        )
    )


def test_tanh_preserves_negative_zero_and_its_positive_derivative() -> None:
    value = jnp.float32(-0.0)

    assert bool(jnp.signbit(tanh(value)))
    assert bool(jnp.signbit(jax.jit(tanh)(value)))
    assert float(jax.grad(tanh)(value)) == 1.0
    assert float(jax.jit(jax.grad(tanh))(value)) == 1.0


def test_tanh_preserves_float32_subnormals_and_reference_gradients() -> None:
    smallest_positive = jnp.nextafter(jnp.float32(0), jnp.float32(1))

    for value in (-smallest_positive, smallest_positive):
        reference_output = jnp.tanh(value)
        reference_gradient = jax.grad(jnp.tanh)(value)

        assert float(reference_output) != 0.0
        assert bool(jnp.equal(tanh(value), reference_output))
        assert bool(jnp.equal(jax.jit(tanh)(value), reference_output))
        assert bool(jnp.equal(jax.grad(tanh)(value), reference_gradient))
        assert bool(jnp.equal(jax.jit(jax.grad(tanh))(value), reference_gradient))


@pytest.mark.parametrize("approximate", [True, False])
def test_gelu_gradient_matches_jax_reference(approximate: bool) -> None:
    values = jnp.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    gradient = jax.vmap(jax.grad(partial(gelu, approximate=approximate)))(values)
    expected = jax.vmap(jax.grad(partial(jax.nn.gelu, approximate=approximate)))(values)

    assert bool(jnp.allclose(gradient, expected, rtol=1e-5, atol=1e-6))
