"""Functional neural-network layers provided by MicroANNima."""

from math import sqrt

import jax.numpy as jnp
import numpy as np
from jax import Array, random
from jax.typing import ArrayLike, DTypeLike

_FLOAT32_DTYPE: np.dtype[np.float32] = np.dtype("float32")


def dense(
    inputs: ArrayLike,
    kernel: ArrayLike,
    bias: ArrayLike | None = None,
    /,
) -> Array:
    """Apply an affine transform to the last input dimension.

    ``kernel`` has shape ``(in_features, out_features)``. Inputs have shape
    ``(..., in_features)`` and outputs have shape ``(..., out_features)``.
    When provided, ``bias`` has shape ``(out_features,)``.
    """
    values = jnp.asarray(inputs)
    weights = jnp.asarray(kernel)

    if values.ndim < 1:
        raise ValueError(
            f"dense inputs must have at least one dimension, got shape {values.shape}"
        )
    if weights.ndim != 2:
        raise ValueError(
            "dense kernel must have shape (in_features, out_features), "
            + f"got shape {weights.shape}"
        )
    if values.shape[-1] != weights.shape[0]:
        raise ValueError(
            "dense input feature dimension must match kernel in_features: "
            + f"got inputs shape {values.shape} and kernel shape {weights.shape}"
        )

    outputs = jnp.matmul(values, weights)
    if bias is None:
        return outputs

    offsets = jnp.asarray(bias)
    if offsets.ndim != 1 or offsets.shape[0] != weights.shape[1]:
        raise ValueError(
            f"dense bias must have shape ({weights.shape[1]},), "
            + f"got shape {offsets.shape}"
        )
    return outputs + offsets


def _positive_dimension(value: int, name: str, /) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def init_dense(
    key: Array,
    in_features: int,
    out_features: int,
    /,
    *,
    use_bias: bool = True,
    dtype: DTypeLike = _FLOAT32_DTYPE,
) -> tuple[Array, Array | None]:
    """Initialize a Dense kernel with Glorot-uniform weights.

    The kernel has shape ``(in_features, out_features)``. When requested, the
    zero-initialized bias has shape ``(out_features,)``.
    """
    _positive_dimension(in_features, "in_features")
    _positive_dimension(out_features, "out_features")

    resolved_dtype: np.dtype = jnp.dtype(dtype)
    if not jnp.issubdtype(resolved_dtype, jnp.floating):
        raise TypeError(
            "init_dense dtype must be a real floating-point dtype, "
            + f"got {resolved_dtype}"
        )

    # Layer dimensions are static, so the Glorot bound is a host scalar.
    limit = sqrt(6.0 / (in_features + out_features))
    kernel = random.uniform(
        key,
        shape=(in_features, out_features),
        dtype=resolved_dtype,
        minval=-limit,
        maxval=limit,
    )
    bias = jnp.zeros((out_features,), dtype=resolved_dtype) if use_bias else None
    return kernel, bias


__all__ = ["dense", "init_dense"]
