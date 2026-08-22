"""Public package for MicroANNima."""

from importlib.metadata import version

from microannima import metrics, optimizers, serialization, training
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
from microannima.losses import (
    bce_with_logits,
    binary_cross_entropy_with_logits,
    cross_entropy_with_logits,
    mae,
    mean_absolute_error,
    mean_squared_error,
    mse,
)
from microannima.metrics import rmse, root_mean_squared_error
from microannima.models import DenseConfig, init_mlp, mlp
from microannima.serialization import (
    IncompatibleArtifactError,
    InvalidParameterTreeError,
    SerializationError,
    SerializationFormatError,
    load_parameters,
    save_parameters,
)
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
    "IncompatibleArtifactError",
    "InvalidParameterTreeError",
    "SerializationError",
    "SerializationFormatError",
    "bce_with_logits",
    "binary_cross_entropy_with_logits",
    "cross_entropy_with_logits",
    "dense",
    "evaluate",
    "evaluate_step",
    "fit",
    "gelu",
    "identity",
    "init_dense",
    "init_mlp",
    "linear",
    "load_parameters",
    "mae",
    "mean_absolute_error",
    "mean_squared_error",
    "metrics",
    "mlp",
    "mse",
    "optimizers",
    "predict_step",
    "relu",
    "rmse",
    "root_mean_squared_error",
    "save_parameters",
    "serialization",
    "sigmoid",
    "silu",
    "swish",
    "tanh",
    "train_epoch",
    "train_step",
    "training",
]
