from importlib.metadata import version

import microannima
from microannima import (
    activations,
    layers,
    losses,
    metrics,
    models,
    optimizers,
    serialization,
    training,
)


def test_package_exposes_distribution_version() -> None:
    assert microannima.__version__ == version("microannima")


def test_package_exposes_intentional_public_api() -> None:
    activation_names = {
        "gelu",
        "identity",
        "linear",
        "relu",
        "sigmoid",
        "silu",
        "swish",
        "tanh",
    }

    assert set(activations.__all__) == activation_names
    layer_names = {"dense", "init_dense"}

    assert set(layers.__all__) == layer_names
    loss_names = {
        "bce_with_logits",
        "binary_cross_entropy_with_logits",
        "cross_entropy_with_logits",
        "mae",
        "mean_absolute_error",
        "mean_squared_error",
        "mse",
    }

    assert set(losses.__all__) == loss_names
    metric_names = {
        "mae",
        "mean_absolute_error",
        "mean_squared_error",
        "mse",
        "rmse",
        "root_mean_squared_error",
    }

    assert set(metrics.__all__) == metric_names
    optimizer_names = {"init_momentum_sgd", "momentum_sgd", "sgd"}

    assert set(optimizers.__all__) == optimizer_names
    training_names = {
        "evaluate",
        "evaluate_step",
        "fit",
        "predict_step",
        "train_epoch",
        "train_step",
    }

    assert set(training.__all__) == training_names
    serialization_names = {
        "IncompatibleArtifactError",
        "InvalidParameterTreeError",
        "SerializationError",
        "SerializationFormatError",
        "load_parameters",
        "save_parameters",
    }

    assert set(serialization.__all__) == serialization_names
    model_names = {"DenseConfig", "init_mlp", "mlp"}

    assert set(models.__all__) == model_names
    assert set(microannima.__all__) == {
        "__version__",
        *activation_names,
        *layer_names,
        *loss_names,
        "metrics",
        *model_names,
        "optimizers",
        "rmse",
        "root_mean_squared_error",
        *serialization_names,
        "serialization",
        *training_names,
        "training",
    }
    for name in activation_names:
        assert getattr(microannima, name) is getattr(activations, name)
    for name in layer_names:
        assert getattr(microannima, name) is getattr(layers, name)
    for name in loss_names:
        assert getattr(microannima, name) is getattr(losses, name)
    assert microannima.metrics is metrics
    assert microannima.optimizers is optimizers
    assert microannima.serialization is serialization
    for name in serialization_names:
        assert getattr(microannima, name) is getattr(serialization, name)
    assert microannima.training is training
    assert microannima.evaluate is training.evaluate
    assert microannima.evaluate_step is training.evaluate_step
    assert microannima.fit is training.fit
    assert microannima.predict_step is training.predict_step
    assert microannima.train_epoch is training.train_epoch
    assert microannima.train_step is training.train_step
    assert metrics.mse is losses.mse
    assert metrics.mae is losses.mae
    assert losses.mean_absolute_error is losses.mae
    assert losses.mean_squared_error is losses.mse
    assert losses.binary_cross_entropy_with_logits is losses.bce_with_logits
    assert metrics.mean_absolute_error is metrics.mae
    assert metrics.mean_squared_error is metrics.mse
    assert microannima.binary_cross_entropy_with_logits is microannima.bce_with_logits
    assert not hasattr(losses, "categorical_cross_entropy_with_logits")
    assert not hasattr(losses, "ce_with_logits")
    assert not hasattr(microannima, "categorical_cross_entropy_with_logits")
    assert not hasattr(microannima, "ce_with_logits")
    assert not hasattr(metrics, "bce_with_logits")
    assert not hasattr(metrics, "binary_cross_entropy_with_logits")
    assert metrics.root_mean_squared_error is metrics.rmse
    assert microannima.rmse is metrics.rmse
    assert microannima.root_mean_squared_error is metrics.rmse
    for name in model_names:
        assert getattr(microannima, name) is getattr(models, name)
