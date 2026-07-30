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
from microannima.models import DenseConfig, init_mlp, mlp

__version__ = version("microannima")

__all__ = [
    "__version__",
    "DenseConfig",
    "dense",
    "gelu",
    "identity",
    "init_dense",
    "init_mlp",
    "linear",
    "mlp",
    "relu",
    "sigmoid",
    "silu",
    "swish",
    "tanh",
]
