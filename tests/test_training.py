import inspect
from collections.abc import Iterator
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from jax.typing import ArrayLike

from microannima import (
    evaluate,
    evaluate_step,
    mean_squared_error,
    predict_step,
    train_epoch,
    train_step,
    training,
)

type PyTree = Any


def linear_model(features: ArrayLike, parameters: PyTree) -> Array:
    values = jnp.asarray(features)
    return values @ parameters["weight"] + parameters["bias"]


def fail_if_called_model(features: ArrayLike, parameters: PyTree) -> Array:
    del features, parameters
    raise AssertionError("model called")


def fail_if_called_loss(predictions: ArrayLike, targets: ArrayLike) -> Array:
    del predictions, targets
    raise AssertionError("loss called")


@pytest.mark.parametrize("epochs", [True, False, 1.0, "1", jnp.array(1)])
def test_fit_rejects_non_builtin_integer_epochs_without_calling_factory(
    epochs: object,
) -> None:
    calls = 0

    def batch_factory() -> list[tuple[ArrayLike, ArrayLike]]:
        nonlocal calls
        calls += 1
        return []

    with pytest.raises(TypeError, match="epochs must be a built-in int"):
        training.fit(
            {},
            batch_factory,
            linear_model,
            mean_squared_error,
            0.1,
            cast("int", epochs),
        )

    assert calls == 0


def test_fit_rejects_negative_epochs_without_calling_factory() -> None:
    calls = 0

    def batch_factory() -> list[tuple[ArrayLike, ArrayLike]]:
        nonlocal calls
        calls += 1
        return []

    with pytest.raises(ValueError, match="epochs must be non-negative"):
        training.fit({}, batch_factory, linear_model, mean_squared_error, 0.1, -1)

    assert calls == 0


def test_fit_zero_epochs_returns_inputs_without_calling_any_boundary() -> None:
    parameters = {"weight": jnp.array(1.0)}

    def fail(*args: object) -> Any:
        del args
        raise AssertionError("boundary called")

    returned_parameters, losses = training.fit(
        parameters,
        fail,
        fail,
        fail,
        0.1,
        0,
    )

    assert returned_parameters is parameters
    assert losses == ()


def test_fit_delegates_each_fresh_iterator_once_and_threads_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial_parameters = {"epoch": 0}
    returned_parameters = [{"epoch": 1}, {"epoch": 2}, {"epoch": 3}]
    returned_losses = [jnp.array(3.0), jnp.array(2.0), jnp.array(1.0)]
    iterables = [iter([(epoch, epoch)]) for epoch in range(3)]
    factory_calls = 0
    train_calls: list[tuple[PyTree, object, object, object, object]] = []

    def batch_factory() -> Iterator[tuple[ArrayLike, ArrayLike]]:
        nonlocal factory_calls
        iterable = iterables[factory_calls]
        factory_calls += 1
        return iterable

    def model(features: ArrayLike, parameters: PyTree) -> Array:
        del features, parameters
        raise AssertionError("model must remain delegated to train_epoch")

    def loss(predictions: ArrayLike, targets: ArrayLike) -> Array:
        del predictions, targets
        raise AssertionError("loss must remain delegated to train_epoch")

    learning_rate = jnp.array(0.1)

    def fake_train_epoch(
        parameters: PyTree,
        batches: object,
        delegated_model: object,
        delegated_loss: object,
        delegated_learning_rate: object,
        /,
    ) -> tuple[PyTree, Array]:
        call_index = len(train_calls)
        train_calls.append(
            (
                parameters,
                batches,
                delegated_model,
                delegated_loss,
                delegated_learning_rate,
            )
        )
        return returned_parameters[call_index], returned_losses[call_index]

    monkeypatch.setattr(training, "train_epoch", fake_train_epoch)

    final_parameters, epoch_losses = training.fit(
        initial_parameters,
        batch_factory,
        model,
        loss,
        learning_rate,
        3,
    )

    assert factory_calls == 3
    assert len(train_calls) == 3
    assert [call[0] for call in train_calls] == [
        initial_parameters,
        returned_parameters[0],
        returned_parameters[1],
    ]
    assert all(
        call[1] is iterable
        for call, iterable in zip(train_calls, iterables, strict=True)
    )
    assert all(call[2] is model for call in train_calls)
    assert all(call[3] is loss for call in train_calls)
    assert all(call[4] is learning_rate for call in train_calls)
    assert final_parameters is returned_parameters[-1]
    assert all(
        actual is expected
        for actual, expected in zip(epoch_losses, returned_losses, strict=True)
    )
    assert all(isinstance(value, Array) and value.ndim == 0 for value in epoch_losses)


@pytest.mark.parametrize("value", [jnp.nan, jnp.inf, -jnp.inf])
def test_fit_preserves_non_finite_epoch_losses(
    monkeypatch: pytest.MonkeyPatch, value: Array
) -> None:
    def fake_train_epoch(*args: object) -> tuple[PyTree, Array]:
        parameters, *_ = args
        return parameters, value

    monkeypatch.setattr(training, "train_epoch", fake_train_epoch)

    _, losses = training.fit(
        {}, lambda: iter(()), fail_if_called_model, fail_if_called_loss, 0.1, 1
    )

    assert losses == (value,)
    assert losses[0] is value


@pytest.mark.parametrize("failure_boundary", ["factory", "train_epoch"])
def test_fit_stops_at_first_failure_and_propagates_it_unchanged(
    monkeypatch: pytest.MonkeyPatch, failure_boundary: str
) -> None:
    failure = RuntimeError(f"{failure_boundary} sentinel")
    factory_calls = 0
    train_calls = 0

    def batch_factory() -> Iterator[tuple[ArrayLike, ArrayLike]]:
        nonlocal factory_calls
        factory_calls += 1
        if failure_boundary == "factory" and factory_calls == 2:
            raise failure
        return iter([(jnp.ones(1), jnp.zeros(1))])

    def fake_train_epoch(*args: object) -> tuple[PyTree, Array]:
        nonlocal train_calls
        parameters, *_ = args
        train_calls += 1
        if failure_boundary == "train_epoch" and train_calls == 2:
            raise failure
        return parameters, jnp.array(float(train_calls))

    monkeypatch.setattr(training, "train_epoch", fake_train_epoch)

    with pytest.raises(RuntimeError, match=f"{failure_boundary} sentinel") as raised:
        training.fit(
            {}, batch_factory, fail_if_called_model, fail_if_called_loss, 0.1, 3
        )

    assert raised.value is failure
    assert factory_calls == 2
    assert train_calls == (1 if failure_boundary == "factory" else 2)


def test_fit_propagates_empty_iterator_failure_without_starting_later_epochs() -> None:
    factory_calls = 0

    def batch_factory() -> Iterator[tuple[ArrayLike, ArrayLike]]:
        nonlocal factory_calls
        factory_calls += 1
        return iter(())

    with pytest.raises(ValueError, match="training requires at least one batch"):
        training.fit({}, batch_factory, linear_model, mean_squared_error, 0.1, 3)

    assert factory_calls == 1


def test_fit_is_deterministic_and_does_not_mutate_caller_owned_values() -> None:
    parameters = {"weight": jnp.array([[0.5]]), "bias": jnp.array([0.0])}
    batches = [
        (np.array([[1.0], [2.0]]), np.array([[0.0], [0.0]])),
        (np.array([[3.0]]), np.array([[1.0]])),
    ]
    original_parameters = jax.tree.map(jnp.copy, parameters)
    original_batches = [
        (np.copy(features), np.copy(targets)) for features, targets in batches
    ]

    def batch_factory() -> Iterator[tuple[ArrayLike, ArrayLike]]:
        return iter(batches)

    first = training.fit(
        parameters, batch_factory, linear_model, mean_squared_error, 0.05, 2
    )
    second = training.fit(
        parameters, batch_factory, linear_model, mean_squared_error, 0.05, 2
    )

    assert jax.tree.all(jax.tree.map(jnp.array_equal, first, second))
    assert jax.tree.all(jax.tree.map(jnp.array_equal, parameters, original_parameters))
    assert all(
        np.array_equal(current, original)
        for batch, original_batch in zip(batches, original_batches, strict=True)
        for current, original in zip(batch, original_batch, strict=True)
    )


def test_fit_has_exact_positional_only_signature() -> None:
    signature = inspect.signature(training.fit)

    assert tuple(signature.parameters) == (
        "parameters",
        "batch_factory",
        "model",
        "loss",
        "learning_rate",
        "epochs",
    )
    assert all(
        parameter.kind is inspect.Parameter.POSITIONAL_ONLY
        for parameter in signature.parameters.values()
    )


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


def test_train_epoch_threads_parameters_and_weights_batch_losses_by_samples() -> None:
    calls = {"model": 0, "loss": 0}

    def model(features: ArrayLike, parameters: PyTree) -> Array:
        calls["model"] += 1
        return jnp.asarray(features) * parameters

    def loss(predictions: ArrayLike, targets: ArrayLike) -> Array:
        calls["loss"] += 1
        return jnp.mean((jnp.asarray(predictions) - jnp.asarray(targets)) ** 2)

    parameters, epoch_loss = train_epoch(
        jnp.array(1.0),
        [
            (jnp.ones(1), jnp.zeros(1)),
            (jnp.full(3, 2.0), jnp.zeros(3)),
        ],
        model,
        loss,
        0.1,
    )

    assert bool(jnp.allclose(parameters, jnp.array(0.16)))
    assert bool(jnp.allclose(epoch_loss, jnp.array(2.17)))
    assert calls == {"model": 2, "loss": 2}


def test_train_epoch_accepts_one_shot_numpy_batches_without_mutating_inputs() -> None:
    class OneShotBatches:
        def __init__(self, batches: list[tuple[ArrayLike, ArrayLike]]) -> None:
            self.batches = batches
            self.iterations = 0

        def __iter__(self) -> Iterator[tuple[ArrayLike, ArrayLike]]:
            self.iterations += 1
            if self.iterations > 1:
                raise AssertionError("batches were replayed")
            yield from self.batches

    parameters = {"scale": jnp.array(0.5)}
    batches: list[tuple[ArrayLike, ArrayLike]] = [
        (np.array([1.0, 2.0]), np.array([0.0, 0.0])),
        (np.array([3.0]), np.array([1.0])),
    ]
    iterable = OneShotBatches(batches)
    original_parameters = jax.tree.map(jnp.copy, parameters)
    original_batches = [
        (np.copy(features), np.copy(targets)) for features, targets in batches
    ]

    def model(features: ArrayLike, values: PyTree) -> Array:
        return jnp.asarray(features) * values["scale"]

    first = train_epoch(
        parameters, iterable, model, mean_squared_error, jnp.array(0.05)
    )
    second = train_epoch(
        parameters, batches, model, mean_squared_error, jnp.array(0.05)
    )

    assert jax.tree.all(jax.tree.map(jnp.array_equal, first, second))
    assert jax.tree.all(jax.tree.map(jnp.isfinite, first))
    assert iterable.iterations == 1
    assert jax.tree.all(jax.tree.map(jnp.array_equal, parameters, original_parameters))
    assert all(
        np.array_equal(current, original)
        for batch, original_batch in zip(batches, original_batches, strict=True)
        for current, original in zip(batch, original_batch, strict=True)
    )


@pytest.mark.parametrize("targets", [jnp.array(1.0), jnp.empty((0, 1))])
def test_train_epoch_rejects_invalid_target_batch_before_train_step(
    targets: Array,
) -> None:
    calls = 0

    def model(features: ArrayLike, parameters: PyTree) -> Array:
        nonlocal calls
        calls += 1
        del parameters
        return jnp.asarray(features)

    with pytest.raises(ValueError):
        train_epoch({}, [(jnp.empty((0, 1)), targets)], model, mean_squared_error, 0.1)

    assert calls == 0


def test_train_epoch_rejects_an_empty_iterable_without_calling_model() -> None:
    calls = 0

    def model(features: ArrayLike, parameters: PyTree) -> Array:
        nonlocal calls
        calls += 1
        del parameters
        return jnp.asarray(features)

    with pytest.raises(ValueError, match="at least one batch"):
        train_epoch({}, iter(()), model, mean_squared_error, 0.1)

    assert calls == 0


@pytest.mark.parametrize("batch", [(jnp.ones(1),), (jnp.ones(1),) * 3])
def test_train_epoch_propagates_native_malformed_batch_unpacking(
    batch: tuple[Array, ...],
) -> None:
    with pytest.raises(ValueError, match="unpack"):
        train_epoch(
            {},
            cast("list[tuple[ArrayLike, ArrayLike]]", [batch]),
            linear_model,
            mean_squared_error,
            0.1,
        )


def test_train_epoch_propagates_target_conversion_failure() -> None:
    failure = RuntimeError("conversion sentinel")

    class InvalidTargets:
        def __jax_array__(self) -> Array:
            raise failure

    with pytest.raises(RuntimeError, match="conversion sentinel") as raised:
        train_epoch(
            jnp.ones(1),
            cast(
                "list[tuple[ArrayLike, ArrayLike]]",
                [(jnp.ones(1), InvalidTargets())],
            ),
            lambda features, parameters: jnp.asarray(features) * parameters,
            mean_squared_error,
            0.1,
        )

    assert raised.value is failure


@pytest.mark.parametrize("boundary", ["model", "loss"])
def test_train_epoch_propagates_delegated_callable_failure_identity(
    boundary: str,
) -> None:
    failure = RuntimeError(f"{boundary} sentinel")

    def model(features: ArrayLike, parameters: PyTree) -> Array:
        if boundary == "model":
            raise failure
        return jnp.asarray(features) * parameters

    def loss(predictions: ArrayLike, targets: ArrayLike) -> Array:
        if boundary == "loss":
            raise failure
        return mean_squared_error(predictions, targets)

    with pytest.raises(RuntimeError, match=f"{boundary} sentinel") as raised:
        train_epoch(
            jnp.ones(1),
            [(jnp.ones(1), jnp.zeros(1))],
            model,
            loss,
            0.1,
        )

    assert raised.value is failure


@pytest.mark.parametrize(
    ("parameters", "learning_rate", "error", "message"),
    [
        (jnp.ones(1), jnp.array([0.1]), ValueError, "learning_rate must be a scalar"),
        (
            jnp.array([1], dtype=jnp.int32),
            0.1,
            TypeError,
            "grad requires real- or complex-valued inputs",
        ),
    ],
)
def test_train_epoch_propagates_sgd_and_autodiff_failures(
    parameters: Array,
    learning_rate: ArrayLike,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        train_epoch(
            parameters,
            [(jnp.ones(1), jnp.zeros(1))],
            lambda features, values: jnp.asarray(features) * values,
            mean_squared_error,
            learning_rate,
        )


@pytest.mark.parametrize("value", [jnp.nan, jnp.inf, -jnp.inf])
def test_train_epoch_propagates_non_finite_losses_and_parameters(value: Array) -> None:
    parameters, epoch_loss = train_epoch(
        jnp.array(1.0),
        [(jnp.ones(1), jnp.zeros(1))],
        lambda features, current: jnp.asarray(features) * current,
        lambda predictions, targets: jnp.asarray(value) * jnp.mean(predictions),
        0.1,
    )

    if bool(jnp.isnan(value)):
        assert bool(jnp.isnan(epoch_loss))
        assert bool(jnp.isnan(parameters))
    else:
        assert bool(jnp.equal(epoch_loss, value))
        assert bool(jnp.isinf(parameters))


def test_train_epoch_has_exact_positional_only_signature() -> None:
    signature = inspect.signature(train_epoch)

    assert tuple(signature.parameters) == (
        "parameters",
        "batches",
        "model",
        "loss",
        "learning_rate",
    )
    assert all(
        parameter.kind is inspect.Parameter.POSITIONAL_ONLY
        for parameter in signature.parameters.values()
    )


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


def test_evaluate_weights_unequal_batches_and_calls_model_once_per_batch() -> None:
    calls = {"model": 0, "metric": 0}

    def model(features: ArrayLike, parameters: PyTree) -> Array:
        calls["model"] += 1
        return jnp.asarray(features) * parameters

    def batch_mean(predictions: ArrayLike, targets: ArrayLike) -> Array:
        calls["metric"] += 1
        return jnp.mean(jnp.asarray(predictions) - jnp.asarray(targets))

    result = evaluate(
        jnp.array(1.0),
        [
            (jnp.array([2.0]), jnp.zeros(1)),
            (jnp.array([4.0, 6.0, 8.0]), jnp.zeros(3)),
        ],
        model,
        {"mean_error": batch_mean},
    )

    assert bool(jnp.array_equal(result["mean_error"], jnp.array(5.0)))
    assert bool(jnp.isfinite(result["mean_error"]))
    assert calls == {"model": 2, "metric": 2}


def test_evaluate_accepts_one_shot_numpy_batches_without_mutating_inputs() -> None:
    class OneShotBatches:
        def __init__(self, batches: list[tuple[ArrayLike, ArrayLike]]) -> None:
            self.batches = batches
            self.iterations = 0

        def __iter__(self) -> Iterator[tuple[ArrayLike, ArrayLike]]:
            self.iterations += 1
            if self.iterations > 1:
                raise AssertionError("batches were replayed")
            yield from self.batches

    parameters = {"scale": jnp.array(2.0)}
    batches: list[tuple[ArrayLike, ArrayLike]] = [
        (np.array([1.0, 2.0]), np.array([0.0, 0.0])),
        (np.array([3.0]), np.array([0.0])),
    ]
    iterable = OneShotBatches(batches)

    def model(features: ArrayLike, values: PyTree) -> Array:
        return jnp.asarray(features) * values["scale"]

    metrics = {"mean": lambda predictions, targets: jnp.mean(predictions - targets)}
    original_parameters = jax.tree.map(jnp.copy, parameters)
    original_batches = [
        (np.copy(features), np.copy(targets)) for features, targets in batches
    ]
    original_metrics = metrics.copy()

    first = evaluate(parameters, iterable, model, metrics)
    second = evaluate(parameters, batches, model, metrics)

    assert jax.tree.all(jax.tree.map(jnp.array_equal, first, second))
    assert iterable.iterations == 1
    assert jax.tree.all(jax.tree.map(jnp.array_equal, parameters, original_parameters))
    assert all(
        np.array_equal(current, original)
        for batch, original_batch in zip(batches, original_batches, strict=True)
        for current, original in zip(batch, original_batch, strict=True)
    )
    assert metrics == original_metrics


@pytest.mark.parametrize("targets", [jnp.array(1.0), jnp.empty((0, 1))])
def test_evaluate_rejects_invalid_target_batch_before_model_call(
    targets: Array,
) -> None:
    calls = 0

    def model(features: ArrayLike, parameters: PyTree) -> Array:
        nonlocal calls
        calls += 1
        del parameters
        return jnp.asarray(features)

    with pytest.raises(ValueError):
        evaluate({}, [(jnp.empty((0, 1)), targets)], model, {})

    assert calls == 0


def test_evaluate_rejects_an_empty_iterable_without_calling_model() -> None:
    calls = 0

    def model(features: ArrayLike, parameters: PyTree) -> Array:
        nonlocal calls
        calls += 1
        del parameters
        return jnp.asarray(features)

    with pytest.raises(ValueError, match="at least one batch"):
        evaluate({}, iter(()), model, {})

    assert calls == 0


@pytest.mark.parametrize("batch", [(jnp.ones(1),), (jnp.ones(1),) * 3])
def test_evaluate_propagates_native_malformed_batch_unpacking(
    batch: tuple[Array, ...],
) -> None:
    with pytest.raises(ValueError, match="unpack"):
        evaluate(
            {},
            cast("list[tuple[ArrayLike, ArrayLike]]", [batch]),
            linear_model,
            {},
        )


@pytest.mark.parametrize("boundary", ["model", "metric"])
def test_evaluate_propagates_delegated_failure_identity(boundary: str) -> None:
    failure = RuntimeError(f"{boundary} sentinel")

    def model(features: ArrayLike, parameters: PyTree) -> Array:
        if boundary == "model":
            raise failure
        del parameters
        return jnp.asarray(features)

    def metric(predictions: ArrayLike, targets: ArrayLike) -> Array:
        del predictions, targets
        raise failure

    with pytest.raises(RuntimeError, match=f"{boundary} sentinel") as raised:
        evaluate(
            {},
            [(jnp.ones(1), jnp.zeros(1))],
            model,
            {"failure": metric} if boundary == "metric" else {},
        )

    assert raised.value is failure


def test_evaluate_rejects_non_scalar_metric_results() -> None:
    def non_scalar_metric(predictions: ArrayLike, targets: ArrayLike) -> Array:
        del targets
        return jnp.asarray(predictions)

    with pytest.raises(ValueError, match="scalar"):
        evaluate(
            {},
            [(jnp.ones(2), jnp.zeros(2))],
            lambda features, parameters: jnp.asarray(features),
            {"values": non_scalar_metric},
        )


@pytest.mark.parametrize("value", [jnp.nan, jnp.inf, -jnp.inf])
def test_evaluate_propagates_non_finite_aggregates(value: Array) -> None:
    result = evaluate(
        {},
        [(jnp.ones(1), jnp.zeros(1))],
        lambda features, parameters: jnp.asarray(features),
        {"value": lambda predictions, targets: jnp.asarray(value)},
    )

    if bool(jnp.isnan(value)):
        assert bool(jnp.isnan(result["value"]))
    else:
        assert bool(jnp.equal(result["value"], value))


def test_evaluate_with_empty_metrics_traverses_and_models_every_batch() -> None:
    calls = 0

    def model(features: ArrayLike, parameters: PyTree) -> Array:
        nonlocal calls
        calls += 1
        del parameters
        return jnp.asarray(features)

    result = evaluate(
        {},
        [(jnp.ones(1), jnp.zeros(1)), (jnp.ones(2), jnp.zeros(2))],
        model,
        {},
    )

    assert result == {}
    assert calls == 2


def test_evaluate_has_exact_positional_only_signature() -> None:
    signature = inspect.signature(evaluate)

    assert tuple(signature.parameters) == ("parameters", "batches", "model", "metrics")
    assert all(
        parameter.kind is inspect.Parameter.POSITIONAL_ONLY
        for parameter in signature.parameters.values()
    )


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
