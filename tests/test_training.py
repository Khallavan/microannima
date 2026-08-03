from typing import Any

import jax
import jax.numpy as jnp
import pytest
from jax import Array
from jax.typing import ArrayLike

from microannima import evaluate_step, mean_squared_error, predict_step, train_step

type PyTree = Any


def linear_model(features: ArrayLike, parameters: PyTree) -> Array:
    values = jnp.asarray(features)
    return values @ parameters["weight"] + parameters["bias"]


def test_train_step_applies_exact_analytical_sgd_update() -> None:
    parameters = {
        "weight": jnp.array([[1.0]]),
        "bias": jnp.array([0.0]),
    }
    features = jnp.array([[1.0], [2.0]])
    targets = jnp.zeros((2, 1))

    updated, loss_value, gradients = train_step(
        parameters,
        features,
        targets,
        linear_model,
        mean_squared_error,
        0.1,
    )

    assert bool(jnp.array_equal(loss_value, jnp.array(2.5)))
    assert bool(jnp.array_equal(gradients["weight"], jnp.array([[5.0]])))
    assert bool(jnp.array_equal(gradients["bias"], jnp.array([3.0])))
    assert bool(jnp.array_equal(updated["weight"], jnp.array([[0.5]])))
    assert bool(jnp.allclose(updated["bias"], jnp.array([-0.3])))


def test_train_step_gradients_match_independent_value_and_grad_reference() -> None:
    parameters = {
        "weight": jnp.array([[0.75], [-0.25]]),
        "bias": jnp.array([0.5]),
    }
    features = jnp.array([[1.0, 2.0], [-1.0, 3.0], [0.5, -2.0]])
    targets = jnp.array([[0.0], [1.0], [-0.5]])

    def objective(values: PyTree) -> Array:
        return mean_squared_error(linear_model(features, values), targets)

    expected_loss, expected_gradients = jax.value_and_grad(objective)(parameters)
    _, loss_value, gradients = train_step(
        parameters,
        features,
        targets,
        linear_model,
        mean_squared_error,
        0.05,
    )

    assert bool(jnp.array_equal(loss_value, expected_loss))
    assert jax.tree.all(jax.tree.map(jnp.array_equal, gradients, expected_gradients))


def test_train_step_is_pure_deterministic_finite_and_moves_a_parameter() -> None:
    parameters = {
        "weight": jnp.array([[0.75], [-0.25]]),
        "bias": jnp.array([0.5]),
    }
    features = jnp.array([[1.0, 2.0], [-1.0, 3.0], [0.5, -2.0]])
    targets = jnp.array([[0.0], [1.0], [-0.5]])
    originals = jax.tree.map(jnp.copy, (parameters, features, targets))

    first = train_step(
        parameters,
        features,
        targets,
        linear_model,
        mean_squared_error,
        0.05,
    )
    second = train_step(
        parameters,
        features,
        targets,
        linear_model,
        mean_squared_error,
        0.05,
    )
    updated, loss_value, gradients = first

    assert jax.tree.all(jax.tree.map(jnp.array_equal, first, second))
    assert jax.tree.all(
        jax.tree.map(jnp.array_equal, (parameters, features, targets), originals)
    )
    assert bool(jnp.isfinite(loss_value))
    assert jax.tree.all(
        jax.tree.map(lambda value: bool(jnp.all(jnp.isfinite(value))), gradients)
    )
    assert jax.tree.all(
        jax.tree.map(lambda value: bool(jnp.all(jnp.isfinite(value))), updated)
    )
    assert any(
        not bool(jnp.array_equal(before, after))
        for before, after in zip(
            jax.tree.leaves(parameters), jax.tree.leaves(updated), strict=True
        )
    )


def test_train_step_jit_closure_matches_eager_execution() -> None:
    parameters = {
        "weight": jnp.array([[0.75], [-0.25]]),
        "bias": jnp.array([0.5]),
    }
    features = jnp.array([[1.0, 2.0], [-1.0, 3.0]])
    targets = jnp.array([[0.0], [1.0]])

    def step(
        values: PyTree, batch_features: Array, batch_targets: Array, rate: Array
    ) -> tuple[PyTree, Array, PyTree]:
        return train_step(
            values,
            batch_features,
            batch_targets,
            linear_model,
            mean_squared_error,
            rate,
        )

    eager = step(parameters, features, targets, jnp.array(0.05))
    compiled = jax.jit(step)(parameters, features, targets, jnp.array(0.05))

    assert jax.tree.all(jax.tree.map(jnp.allclose, eager, compiled))


def test_train_step_propagates_model_errors() -> None:
    def failing_model(features: ArrayLike, parameters: PyTree) -> Array:
        del features, parameters
        raise RuntimeError("model sentinel")

    with pytest.raises(RuntimeError, match="model sentinel"):
        train_step(
            jnp.ones(1),
            jnp.ones((1, 1)),
            jnp.ones((1, 1)),
            failing_model,
            mean_squared_error,
            0.1,
        )


@pytest.mark.parametrize(
    ("targets", "message"),
    [
        (jnp.ones(2), "must have exactly the same shape"),
        (jnp.empty((0, 1)), "must contain at least one element"),
    ],
)
def test_train_step_propagates_loss_input_errors(targets: Array, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        train_step(
            {"weight": jnp.ones((1, 1)), "bias": jnp.zeros(1)},
            jnp.ones((2, 1)) if targets.size else jnp.empty((0, 1)),
            targets,
            linear_model,
            mean_squared_error,
            0.1,
        )


def test_train_step_delegates_scalar_objective_requirement_to_jax() -> None:
    def non_scalar_loss(predictions: ArrayLike, targets: ArrayLike) -> Array:
        return jnp.asarray(predictions) - jnp.asarray(targets)

    with pytest.raises(TypeError, match="Gradient only defined for scalar-output"):
        train_step(
            {"weight": jnp.ones((1, 1)), "bias": jnp.zeros(1)},
            jnp.ones((2, 1)),
            jnp.zeros((2, 1)),
            linear_model,
            non_scalar_loss,
            0.1,
        )


@pytest.mark.parametrize(
    ("parameters", "learning_rate", "error", "message"),
    [
        (
            jnp.ones(1),
            jnp.array([0.1]),
            ValueError,
            "sgd learning_rate must be a scalar",
        ),
        (jnp.ones(1), 1, TypeError, "sgd learning_rate must be real floating-point"),
        (
            jnp.array([1], dtype=jnp.int32),
            0.1,
            TypeError,
            "grad requires real- or complex-valued inputs",
        ),
    ],
)
def test_train_step_propagates_sgd_and_differentiation_boundaries(
    parameters: Array,
    learning_rate: ArrayLike,
    error: type[Exception],
    message: str,
) -> None:
    def model(features: ArrayLike, values: PyTree) -> Array:
        return jnp.asarray(features) * values

    with pytest.raises(error, match=message):
        train_step(
            parameters,
            jnp.ones(1),
            jnp.zeros(1),
            model,
            mean_squared_error,
            learning_rate,
        )


def test_evaluate_step_returns_named_results_with_one_call_per_boundary() -> None:
    calls = {"model": 0, "mean": 0, "maximum": 0}

    def model(features: ArrayLike, parameters: PyTree) -> Array:
        calls["model"] += 1
        return jnp.asarray(features) * parameters

    def mean_metric(predictions: ArrayLike, targets: ArrayLike) -> Array:
        calls["mean"] += 1
        return jnp.mean(jnp.asarray(predictions) - jnp.asarray(targets))

    def maximum_metric(predictions: ArrayLike, targets: ArrayLike) -> Array:
        calls["maximum"] += 1
        return jnp.max(jnp.asarray(predictions) - jnp.asarray(targets))

    result = evaluate_step(
        jnp.array(2.0),
        jnp.array([1.0, 3.0]),
        jnp.array([1.0, 2.0]),
        model,
        {"batch_mean": mean_metric, "batch_maximum": maximum_metric},
    )

    assert set(result) == {"batch_mean", "batch_maximum"}
    assert bool(jnp.array_equal(result["batch_mean"], jnp.array(2.5)))
    assert bool(jnp.array_equal(result["batch_maximum"], jnp.array(4.0)))
    assert calls == {"model": 1, "mean": 1, "maximum": 1}


def test_evaluate_step_is_pure_deterministic_and_finite() -> None:
    parameters = {
        "weight": jnp.array([[0.75], [-0.25]]),
        "bias": jnp.array([0.5]),
    }
    features = jnp.array([[1.0, 2.0], [-1.0, 3.0], [0.5, -2.0]])
    targets = jnp.array([[0.0], [1.0], [-0.5]])
    metrics = {"mse": mean_squared_error}
    original_values = jax.tree.map(jnp.copy, (parameters, features, targets))
    original_metrics = metrics.copy()

    first = evaluate_step(parameters, features, targets, linear_model, metrics)
    second = evaluate_step(parameters, features, targets, linear_model, metrics)

    assert jax.tree.all(jax.tree.map(jnp.array_equal, first, second))
    assert jax.tree.all(
        jax.tree.map(
            jnp.array_equal,
            (parameters, features, targets),
            original_values,
        )
    )
    assert metrics == original_metrics
    assert all(bool(jnp.all(jnp.isfinite(value))) for value in first.values())


def test_evaluate_step_supports_jit_through_a_callable_closure() -> None:
    parameters = {
        "weight": jnp.array([[0.75], [-0.25]]),
        "bias": jnp.array([0.5]),
    }
    features = jnp.array([[1.0, 2.0], [-1.0, 3.0]])
    targets = jnp.array([[0.0], [1.0]])
    metrics = {"mse": mean_squared_error}

    def step(
        values: PyTree, batch_features: Array, batch_targets: Array
    ) -> dict[str, Array]:
        return evaluate_step(
            values,
            batch_features,
            batch_targets,
            linear_model,
            metrics,
        )

    eager = step(parameters, features, targets)
    compiled = jax.jit(step)(parameters, features, targets)

    assert jax.tree.all(jax.tree.map(jnp.array_equal, eager, compiled))


def test_evaluate_step_applies_model_for_empty_metrics() -> None:
    calls = 0

    def model(features: ArrayLike, parameters: PyTree) -> Array:
        nonlocal calls
        calls += 1
        return jnp.asarray(features) * parameters

    result = evaluate_step(jnp.array(2.0), jnp.ones(2), jnp.zeros(2), model, {})

    assert result == {}
    assert calls == 1


def test_evaluate_step_propagates_model_errors() -> None:
    def failing_model(features: ArrayLike, parameters: PyTree) -> Array:
        del features, parameters
        raise RuntimeError("model sentinel")

    with pytest.raises(RuntimeError, match="model sentinel"):
        evaluate_step(
            jnp.ones(1),
            jnp.ones((1, 1)),
            jnp.ones((1, 1)),
            failing_model,
            {},
        )


def test_evaluate_step_propagates_metric_errors() -> None:
    def failing_metric(predictions: ArrayLike, targets: ArrayLike) -> Array:
        del predictions, targets
        raise RuntimeError("metric sentinel")

    with pytest.raises(RuntimeError, match="metric sentinel"):
        evaluate_step(
            jnp.ones(1),
            jnp.ones(1),
            jnp.ones(1),
            lambda features, parameters: jnp.asarray(features) * parameters,
            {"failure": failing_metric},
        )


def test_evaluate_step_propagates_non_finite_callable_values() -> None:
    def identity_metric(predictions: ArrayLike, targets: ArrayLike) -> Array:
        del targets
        return jnp.asarray(predictions)

    result = evaluate_step(
        jnp.ones(1),
        jnp.ones(1),
        jnp.ones(1),
        lambda features, parameters: jnp.array([jnp.nan, jnp.inf]),
        {
            "model_values": identity_metric,
            "metric_value": lambda predictions, targets: jnp.asarray(-jnp.inf),
        },
    )

    assert bool(jnp.isnan(result["model_values"][0]))
    assert bool(jnp.isposinf(result["model_values"][1]))
    assert bool(jnp.isneginf(result["metric_value"]))


def test_predict_step_is_deterministic_finite_and_preserves_inputs() -> None:
    parameters = {
        "weight": jnp.array([[0.75], [-0.25]]),
        "bias": jnp.array([0.5]),
    }
    features = jnp.array([[1.0, 2.0], [-1.0, 3.0], [0.5, -2.0]])
    originals = jax.tree.map(jnp.copy, (parameters, features))

    first = predict_step(parameters, features, linear_model)
    second = predict_step(parameters, features, linear_model)

    assert bool(jnp.array_equal(first, second))
    assert bool(jnp.all(jnp.isfinite(first)))
    assert jax.tree.all(
        jax.tree.map(jnp.array_equal, (parameters, features), originals)
    )


def test_predict_step_returns_single_model_result_directly() -> None:
    calls = 0
    model_output = jnp.array([[1, 2], [3, 4]], dtype=jnp.int32)

    def model(features: ArrayLike, parameters: PyTree) -> Array:
        nonlocal calls
        calls += 1
        del features, parameters
        return model_output

    result = predict_step({}, jnp.zeros(1), model)

    assert result is model_output
    assert calls == 1


def test_predict_step_supports_jit_through_a_callable_closure() -> None:
    parameters = {
        "weight": jnp.array([[0.75], [-0.25]]),
        "bias": jnp.array([0.5]),
    }
    features = jnp.array([[1.0, 2.0], [-1.0, 3.0]])

    def step(values: PyTree, batch_features: Array) -> Array:
        return predict_step(values, batch_features, linear_model)

    eager = step(parameters, features)
    compiled = jax.jit(step)(parameters, features)

    assert bool(jnp.array_equal(eager, compiled))


def test_predict_step_propagates_model_failure_unchanged() -> None:
    failure = RuntimeError("model sentinel")

    def failing_model(features: ArrayLike, parameters: PyTree) -> Array:
        del features, parameters
        raise failure

    with pytest.raises(RuntimeError, match="model sentinel") as raised:
        predict_step({}, jnp.ones(1), failing_model)

    assert raised.value is failure
