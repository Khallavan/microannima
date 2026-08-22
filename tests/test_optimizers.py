import jax
import jax.numpy as jnp
import pytest
from jax import Array
from jax.typing import ArrayLike

from microannima import optimizers


@jax.tree_util.register_pytree_node_class
class RegisteredParameters:
    def __init__(self, weight: Array, bias: Array) -> None:
        self.weight = weight
        self.bias = bias

    def tree_flatten(self) -> tuple[tuple[Array, Array], None]:
        return (self.weight, self.bias), None

    @classmethod
    def tree_unflatten(
        cls, auxiliary_data: None, children: tuple[Array, Array]
    ) -> "RegisteredParameters":
        del auxiliary_data
        return cls(*children)


def test_sgd_accepts_a_custom_registered_jax_pytree() -> None:
    parameters = RegisteredParameters(jnp.array([1.0, -2.0]), jnp.array(0.5))
    gradients = RegisteredParameters(jnp.array([0.25, -0.5]), jnp.array(2.0))

    updated = jax.jit(optimizers.sgd)(parameters, gradients, 0.1)

    assert isinstance(updated, RegisteredParameters)
    assert bool(jnp.allclose(updated.weight, jnp.array([0.975, -1.95])))
    assert bool(jnp.allclose(updated.bias, jnp.array(0.3)))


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


def test_init_momentum_sgd_preserves_nested_parameter_structure_and_dtypes() -> None:
    parameters = {
        "layer": (
            jnp.array([1.0, -2.0], dtype=jnp.float16),
            {"bias": jnp.array(0.5, dtype=jnp.float32), "unused": None},
        ),
        "empty": (),
    }

    state = optimizers.init_momentum_sgd(parameters)

    assert jax.tree.structure(state) == jax.tree.structure(parameters)
    assert state["layer"][1]["unused"] is None
    assert state["empty"] == ()
    assert state["layer"][0].dtype == parameters["layer"][0].dtype
    assert state["layer"][1]["bias"].dtype == parameters["layer"][1]["bias"].dtype
    assert jax.tree.all(jax.tree.map(lambda value: bool(jnp.all(value == 0)), state))
    assert optimizers.init_momentum_sgd(None) is None
    assert optimizers.init_momentum_sgd({}) == {}


@pytest.mark.parametrize(
    "parameters",
    [
        jnp.array([1], dtype=jnp.int32),
        jnp.array([True]),
        jnp.array([1 + 2j]),
    ],
)
def test_init_momentum_sgd_requires_real_floating_parameter_leaves(
    parameters: Array,
) -> None:
    with pytest.raises(
        TypeError, match="parameters must contain real floating-point leaves"
    ):
        optimizers.init_momentum_sgd(parameters)

    with pytest.raises(
        TypeError, match="parameters must contain real floating-point leaves"
    ):
        jax.jit(optimizers.init_momentum_sgd)(parameters)


def test_momentum_sgd_applies_exact_two_step_classical_recurrence() -> None:
    parameters = {"weight": jnp.array([1.0, -2.0])}
    first_gradients = {"weight": jnp.array([0.25, -0.5])}
    second_gradients = {"weight": jnp.array([0.5, 0.25])}
    state = optimizers.init_momentum_sgd(parameters)

    first_parameters, first_state = optimizers.momentum_sgd(
        parameters, first_gradients, state, 0.1, 0.9
    )
    second_parameters, second_state = optimizers.momentum_sgd(
        first_parameters, second_gradients, first_state, 0.1, 0.9
    )

    expected_first_state = 0.9 * state["weight"] + first_gradients["weight"]
    expected_first_parameters = parameters["weight"] - 0.1 * expected_first_state
    expected_second_state = 0.9 * expected_first_state + second_gradients["weight"]
    expected_second_parameters = expected_first_parameters - 0.1 * expected_second_state
    assert bool(jnp.array_equal(first_state["weight"], expected_first_state))
    assert bool(jnp.array_equal(first_parameters["weight"], expected_first_parameters))
    assert bool(jnp.array_equal(second_state["weight"], expected_second_state))
    assert bool(
        jnp.array_equal(second_parameters["weight"], expected_second_parameters)
    )


def test_zero_momentum_is_equivalent_to_sgd_and_preserves_empty_pytrees() -> None:
    parameters = {"weight": jnp.array([1.0, -2.0]), "unused": None}
    gradients = {"weight": jnp.array([0.25, -0.5]), "unused": None}
    state = {"weight": jnp.array([3.0, 4.0]), "unused": None}

    updated, updated_state = optimizers.momentum_sgd(
        parameters, gradients, state, 0.1, 0.0
    )

    assert jax.tree.all(
        jax.tree.map(
            jnp.array_equal, updated, optimizers.sgd(parameters, gradients, 0.1)
        )
    )
    assert jax.tree.all(jax.tree.map(jnp.array_equal, updated_state, gradients))
    assert optimizers.momentum_sgd((), (), (), 0.1, 0.9) == ((), ())
    assert optimizers.momentum_sgd(None, None, None, 0.1, 0.9) == (None, None)


@pytest.mark.parametrize(
    ("parameters", "gradients", "state"),
    [
        ({"weight": jnp.ones(2)}, {"bias": jnp.ones(2)}, {"weight": jnp.zeros(2)}),
        ((jnp.ones(2),), [jnp.ones(2)], (jnp.zeros(2),)),
        ((jnp.ones(2),), (jnp.ones(2),), [jnp.zeros(2)]),
    ],
)
def test_momentum_sgd_requires_all_three_identical_pytree_structures(
    parameters: object, gradients: object, state: object
) -> None:
    with pytest.raises(ValueError, match="identical pytree structures"):
        optimizers.momentum_sgd(parameters, gradients, state, 0.1, 0.9)

    with pytest.raises(ValueError, match="identical pytree structures"):
        jax.jit(optimizers.momentum_sgd)(parameters, gradients, state, 0.1, 0.9)


@pytest.mark.parametrize(
    ("parameters", "gradients", "state"),
    [
        (jnp.ones((2, 1)), jnp.ones(2), jnp.zeros((2, 1))),
        (jnp.ones((2, 1)), jnp.ones((2, 1)), jnp.zeros(2)),
    ],
)
def test_momentum_sgd_requires_exact_corresponding_leaf_shapes(
    parameters: Array, gradients: Array, state: Array
) -> None:
    with pytest.raises(ValueError, match="exactly the same shape"):
        optimizers.momentum_sgd(parameters, gradients, state, 0.1, 0.9)

    with pytest.raises(ValueError, match="exactly the same shape"):
        jax.jit(optimizers.momentum_sgd)(parameters, gradients, state, 0.1, 0.9)


@pytest.mark.parametrize(
    ("parameters", "gradients", "state", "message"),
    [
        (jnp.array([1]), jnp.array([1.0]), jnp.array([0.0]), "parameters"),
        (jnp.array([1.0]), jnp.array([True]), jnp.array([0.0]), "gradients"),
        (jnp.array([1.0]), jnp.array([1.0]), jnp.array([1 + 0j]), "state"),
    ],
)
def test_momentum_sgd_requires_real_floating_numerical_leaves(
    parameters: Array, gradients: Array, state: Array, message: str
) -> None:
    with pytest.raises(
        TypeError, match=rf"{message} must contain real floating-point leaves"
    ):
        optimizers.momentum_sgd(parameters, gradients, state, 0.1, 0.9)

    with pytest.raises(
        TypeError, match=rf"{message} must contain real floating-point leaves"
    ):
        jax.jit(optimizers.momentum_sgd)(parameters, gradients, state, 0.1, 0.9)


@pytest.mark.parametrize("name", ["learning_rate", "momentum"])
def test_momentum_sgd_requires_scalar_hyperparameters(name: str) -> None:
    arguments = {"learning_rate": 0.1, "momentum": 0.9, name: jnp.array([0.1])}

    with pytest.raises(ValueError, match=rf"{name} must be a scalar"):
        optimizers.momentum_sgd(
            jnp.ones(1),
            jnp.ones(1),
            jnp.zeros(1),
            arguments["learning_rate"],
            arguments["momentum"],
        )

    with pytest.raises(ValueError, match=rf"{name} must be a scalar"):
        jax.jit(optimizers.momentum_sgd)(
            jnp.ones(1),
            jnp.ones(1),
            jnp.zeros(1),
            arguments["learning_rate"],
            arguments["momentum"],
        )


@pytest.mark.parametrize("name", ["learning_rate", "momentum"])
@pytest.mark.parametrize("value", [True, 1, 1 + 0j])
def test_momentum_sgd_requires_real_floating_hyperparameter_dtypes(
    name: str, value: ArrayLike
) -> None:
    arguments = {"learning_rate": 0.1, "momentum": 0.9, name: value}

    with pytest.raises(TypeError, match=rf"{name} must be real floating-point"):
        optimizers.momentum_sgd(
            jnp.ones(1),
            jnp.ones(1),
            jnp.zeros(1),
            arguments["learning_rate"],
            arguments["momentum"],
        )

    with pytest.raises(TypeError, match=rf"{name} must be real floating-point"):
        jax.jit(optimizers.momentum_sgd)(
            jnp.ones(1),
            jnp.ones(1),
            jnp.zeros(1),
            arguments["learning_rate"],
            arguments["momentum"],
        )


@pytest.mark.parametrize("learning_rate", [0.0, -0.1, jnp.inf, -jnp.inf, jnp.nan])
def test_momentum_sgd_rejects_invalid_concrete_learning_rates(
    learning_rate: ArrayLike,
) -> None:
    with pytest.raises(ValueError, match="learning_rate must be positive and finite"):
        optimizers.momentum_sgd(
            jnp.ones(1), jnp.ones(1), jnp.zeros(1), learning_rate, 0.9
        )


@pytest.mark.parametrize("momentum", [-0.1, 1.0, 1.1, jnp.inf, -jnp.inf, jnp.nan])
def test_momentum_sgd_rejects_invalid_concrete_momentum(momentum: ArrayLike) -> None:
    with pytest.raises(ValueError, match=r"momentum must be finite and in \[0, 1\)"):
        optimizers.momentum_sgd(jnp.ones(1), jnp.ones(1), jnp.zeros(1), 0.1, momentum)


def test_momentum_sgd_uses_native_jax_mixed_dtype_promotion() -> None:
    parameters = jnp.array([1.0], dtype=jnp.float16)
    gradients = jnp.array([0.25], dtype=jnp.float32)
    state = jnp.array([0.5], dtype=jnp.bfloat16)
    learning_rate = jnp.array(0.1, dtype=jnp.float16)
    momentum = jnp.array(0.9, dtype=jnp.bfloat16)

    updated, updated_state = optimizers.momentum_sgd(
        parameters, gradients, state, learning_rate, momentum
    )
    expected_state = momentum * state + gradients
    expected_parameters = parameters - learning_rate * expected_state

    assert bool(jnp.array_equal(updated_state, expected_state))
    assert updated_state.dtype == expected_state.dtype
    assert bool(jnp.array_equal(updated, expected_parameters))
    assert updated.dtype == expected_parameters.dtype


def test_momentum_sgd_is_pure_and_propagates_non_finite_values() -> None:
    parameters = jnp.array([1.0, jnp.inf, jnp.nan])
    gradients = jnp.array([0.5, 1.0, 1.0])
    state = jnp.array([0.25, jnp.inf, jnp.nan])
    originals = jax.tree.map(jnp.copy, (parameters, gradients, state))

    first = optimizers.momentum_sgd(parameters, gradients, state, 0.1, 0.9)
    second = optimizers.momentum_sgd(parameters, gradients, state, 0.1, 0.9)

    assert jax.tree.all(
        jax.tree.map(
            lambda value, original: jnp.array_equal(value, original, equal_nan=True),
            (parameters, gradients, state),
            originals,
        )
    )
    assert jax.tree.all(
        jax.tree.map(
            lambda left, right: jnp.array_equal(left, right, equal_nan=True),
            first,
            second,
        )
    )
    assert bool(jnp.isnan(first[0][1]))
    assert bool(jnp.isnan(first[0][2]))
    assert bool(jnp.isinf(first[1][1]))
    assert bool(jnp.isnan(first[1][2]))


def test_momentum_sgd_supports_jit_and_autodiff_through_all_update_inputs() -> None:
    parameters = jnp.array([1.0, -2.0])
    gradients = jnp.array([0.25, -0.5])
    state = jnp.array([0.1, 0.2])
    learning_rate = jnp.array(0.1)
    momentum = jnp.array(0.9)

    expected = optimizers.momentum_sgd(
        parameters, gradients, state, learning_rate, momentum
    )
    jitted = jax.jit(optimizers.momentum_sgd)(
        parameters, gradients, state, learning_rate, momentum
    )

    def total(
        parameter_values: Array,
        gradient_values: Array,
        state_values: Array,
        rate: Array,
        momentum_value: Array,
    ) -> Array:
        updated, updated_state = optimizers.momentum_sgd(
            parameter_values,
            gradient_values,
            state_values,
            rate,
            momentum_value,
        )
        return jnp.sum(updated) + jnp.sum(updated_state)

    derivatives = jax.grad(total, argnums=(0, 1, 2, 3, 4))(
        parameters, gradients, state, learning_rate, momentum
    )
    next_state = momentum * state + gradients

    assert jax.tree.all(jax.tree.map(jnp.array_equal, jitted, expected))
    assert bool(jnp.array_equal(derivatives[0], jnp.ones(2)))
    assert bool(jnp.allclose(derivatives[1], jnp.full(2, 1 - learning_rate)))
    assert bool(
        jnp.allclose(derivatives[2], jnp.full(2, momentum * (1 - learning_rate)))
    )
    assert bool(jnp.allclose(derivatives[3], -jnp.sum(next_state)))
    assert bool(jnp.allclose(derivatives[4], (1 - learning_rate) * jnp.sum(state)))
