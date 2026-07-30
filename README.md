# MicroANNima

MicroANNima is an educational, domain-agnostic neural network microframework
built on JAX. The project currently provides its package and backend-validation
foundation, its complete initial activation set, and a functional Dense layer.

## Activations

| Function | Definition |
|---|---|
| `identity` / `linear` | `x` |
| `sigmoid` | `1 / (1 + exp(-x))`, evaluated with a stable sign-aware formula |
| `tanh` | Hyperbolic tangent, evaluated by JAX's stable elemental primitive |
| `relu` | `max(x, 0)`, with derivative `0` at `x = 0` |
| `gelu` | Tanh approximation by default; exact error-function form is optional |
| `silu` / `swish` | `x * sigmoid(x)` |

## Usage

```python
import jax.numpy as jnp

from microannima import gelu, relu

values = jnp.array([-2.0, 0.0, 2.0])
rectified = relu(values)
exact_gelu = gelu(values, approximate=False)
```

Activations accept real-valued inputs and preserve shape. Complex-valued inputs
raise `TypeError`.

## Dense

`dense(inputs, kernel, bias=None)` applies an affine transform to the last input
dimension. A kernel has shape `(in_features, out_features)`, an optional bias has
shape `(out_features,)`, and inputs with shape `(..., in_features)` produce
outputs with shape `(..., out_features)`.

`init_dense(key, in_features, out_features, *, use_bias=True, dtype=float32)`
returns a Glorot-uniform kernel and an optional zero bias. Initialization is
deterministic for the same explicit JAX PRNG key and arguments.

```python
import jax
import jax.numpy as jnp

from microannima import dense, init_dense, relu

kernel, bias = init_dense(jax.random.key(0), 3, 2)
features = jnp.ones((4, 3))
outputs = relu(dense(features, kernel, bias))
```

## Setup

The repository pins the local uv environment to Python 3.13 while package
metadata supports Python 3.12 and later.

```bash
uv sync
uv run pytest
```

The base installation uses portable JAX and does not install CUDA support. The
CPU smoke test selects a CPU device explicitly, so it remains valid in an
environment that also has a GPU.

To force the complete non-CUDA test suite onto the CPU backend:

```bash
JAX_PLATFORMS=cpu uv run pytest -m "not cuda"
```

## NVIDIA CUDA 13

The optional `cuda` extra installs JAX's CUDA 13 packages for supported Linux
systems. It still requires a compatible NVIDIA GPU and driver; it does not make
CUDA available on unsupported hardware or operating systems.

```bash
uv sync --extra cuda
uv run python -c "import jax; print(jax.devices())"
uv run pytest -m cuda
```

The CUDA smoke test skips when JAX cannot access a CUDA device, so ordinary
development and CI runs do not require a GPU.

## Quality Checks

```bash
uv run ruff format --check .
uv run ruff check .
uv run ty check
uv run pytest
uv build
```
