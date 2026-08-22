"""Functional multilayer perceptron composition provided by MicroANNima."""

from collections.abc import Callable, Sequence
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array, random
from jax.typing import ArrayLike, DTypeLike

from microannima.activations import identity
from microannima.layers import dense, init_dense

Activation = Callable[[ArrayLike], Array]
DenseParameters = tuple[Array, Array | None]
MLPParameters = tuple[DenseParameters, ...]
_FLOAT32_DTYPE: np.dtype[np.float32] = np.dtype("float32")


class DenseConfig(NamedTuple):
    """Configure one Dense layer and its immediately following activation."""

    out_features: int
    activation: Activation = identity
    use_bias: bool = True


def _validate_config(layer: DenseConfig, index: int, /) -> None:
    if not isinstance(layer, DenseConfig):
        raise TypeError(f"layer {index} must be a DenseConfig, got {layer!r}")
    if (
        isinstance(layer.out_features, bool)
        or not isinstance(layer.out_features, int)
        or layer.out_features <= 0
    ):
        raise ValueError(
            "out_features must be a positive integer, "
            + f"got {layer.out_features!r} at layer {index}"
        )
    if not callable(layer.activation):
        raise TypeError(f"activation must be callable at layer {index}")
    if not isinstance(layer.use_bias, bool):
        raise TypeError(f"use_bias must be a boolean at layer {index}")


def init_mlp(
    key: Array,
    in_features: int,
    layers: Sequence[DenseConfig],
    /,
    *,
    dtype: DTypeLike = _FLOAT32_DTYPE,
) -> MLPParameters:
    """Initialize an explicit tuple of Dense parameter pairs.

    One PRNG subkey is derived for each configured layer. Each parameter entry is
    ``(kernel, bias_or_none)`` and has the same position as its configuration.
    Empty configurations return an empty tuple.
    """
    if (
        isinstance(in_features, bool)
        or not isinstance(in_features, int)
        or in_features <= 0
    ):
        raise ValueError(f"in_features must be a positive integer, got {in_features!r}")

    resolved_dtype: np.dtype = jnp.dtype(dtype)
    if not jnp.issubdtype(resolved_dtype, jnp.floating):
        raise TypeError(
            f"init_mlp dtype must be a real floating-point dtype, got {resolved_dtype}"
        )

    configuration = tuple(layers)
    for index, layer in enumerate(configuration):
        _validate_config(layer, index)

    keys = random.split(key, len(configuration))
    parameters: list[DenseParameters] = []
    current_features = in_features
    for subkey, layer in zip(keys, configuration, strict=True):
        parameters.append(
            init_dense(
                subkey,
                current_features,
                layer.out_features,
                use_bias=layer.use_bias,
                dtype=resolved_dtype,
            )
        )
        current_features = layer.out_features
    return tuple(parameters)


def mlp(
    inputs: ArrayLike,
    parameters: MLPParameters,
    layers: Sequence[DenseConfig],
    /,
) -> Array:
    """Apply configured Dense layers without hidden state or randomness.

    Every activation is applied immediately after its corresponding Dense layer,
    including the final layer. An empty model returns ``inputs`` as a JAX array.
    """
    configuration = tuple(layers)
    if len(parameters) != len(configuration):
        raise ValueError(
            "mlp parameters and layers must have the same number of entries: "
            + f"got {len(parameters)} parameters and {len(configuration)} layers"
        )

    values = jnp.asarray(inputs)
    for index, (entry, layer) in enumerate(zip(parameters, configuration, strict=True)):
        _validate_config(layer, index)
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError(
                f"mlp parameter entry {index} must be a (kernel, bias_or_none) pair"
            )

        kernel, bias = entry
        weights = jnp.asarray(kernel)
        if weights.ndim != 2 or weights.shape[1] != layer.out_features:
            raise ValueError(
                f"mlp parameter kernel at layer {index} must have out_features "
                + f"{layer.out_features}, got shape {weights.shape}"
            )
        if layer.use_bias and bias is None:
            raise ValueError(f"mlp layer {index} requires a bias parameter")
        if not layer.use_bias and bias is not None:
            raise ValueError(f"mlp layer {index} does not use a bias parameter")

        values = layer.activation(dense(values, weights, bias))
    return values


__all__ = ["DenseConfig", "init_mlp", "mlp"]
