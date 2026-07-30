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
from microannima.layers import dense, init_dense

__version__ = version("microannima")

__all__ = [
    "__version__",
    "dense",
    "gelu",
    "identity",
    "init_dense",
    "linear",
    "relu",
    "sigmoid",
    "silu",
    "swish",
    "tanh",
]
