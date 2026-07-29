from importlib.metadata import version

import microannima
from microannima import activations


def test_package_exposes_distribution_version() -> None:
    assert microannima.__version__ == version("microannima")


def test_package_exposes_intentional_activation_api() -> None:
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
    assert set(microannima.__all__) == {"__version__", *activation_names}
    for name in activation_names:
        assert getattr(microannima, name) is getattr(activations, name)
