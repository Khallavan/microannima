"""Public package for MicroANNima."""

from importlib.metadata import version

from microannima.activations import (
    gelu,
    identity,
    linear,
    relu,
    sigmoid,
    silu,
    swish,
    tanh,
)

__version__ = version("microannima")

__all__ = [
    "__version__",
    "gelu",
    "identity",
    "linear",
    "relu",
    "sigmoid",
    "silu",
    "swish",
    "tanh",
]
