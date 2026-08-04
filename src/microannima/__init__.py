"""Public package for MicroANNima."""

from importlib.metadata import version

from microannima import metrics, optimizers, training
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
from microannima.training import (
    evaluate,
    evaluate_step,
    fit,
    predict_step,
    train_epoch,
    train_step,
)

__version__ = version("microannima")

__all__ = [
    "__version__",
    "DenseConfig",
    "dense",
    "evaluate",
    "evaluate_step",
    "fit",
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
    "predict_step",
    "relu",
    "sigmoid",
    "silu",
    "swish",
    "tanh",
    "train_epoch",
    "train_step",
    "training",
]
