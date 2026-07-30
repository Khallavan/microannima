from importlib.metadata import version

import microannima
from microannima import activations, layers, losses, models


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
    loss_names = {"mean_absolute_error", "mean_squared_error"}

    assert set(losses.__all__) == loss_names
    model_names = {"DenseConfig", "init_mlp", "mlp"}

    assert set(models.__all__) == model_names
    assert set(microannima.__all__) == {
        "__version__",
        *activation_names,
        *layer_names,
        *loss_names,
        *model_names,
    }
    for name in activation_names:
        assert getattr(microannima, name) is getattr(activations, name)
    for name in layer_names:
        assert getattr(microannima, name) is getattr(layers, name)
    for name in loss_names:
        assert getattr(microannima, name) is getattr(losses, name)
    for name in model_names:
        assert getattr(microannima, name) is getattr(models, name)
