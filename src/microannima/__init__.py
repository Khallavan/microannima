"""Public package for MicroANNima."""

from importlib.metadata import version

from microannima import metrics, optimizers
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
from microannima.losses import mean_absolute_error, mean_squared_error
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
    "mean_absolute_error",
    "mean_squared_error",
    "metrics",
    "mlp",
    "optimizers",
    "relu",
    "sigmoid",
    "silu",
    "swish",
    "tanh",
]
