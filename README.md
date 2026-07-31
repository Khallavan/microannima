# MicroANNima

MicroANNima is an educational, domain-agnostic neural network microframework
built on JAX. The project currently provides its package and backend-validation
foundation, its complete initial activation set, a functional Dense layer, and
minimal functional MLP composition, regression losses, regression metrics, and
stateless stochastic gradient descent. Their end-to-end composition is validated
on deterministic synthetic regression under JIT compilation.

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

## MLP Composition

`DenseConfig` is an immutable layer description. Its activation runs immediately
after that Dense layer, including the output layer; the default `identity`
activation leaves the affine output unchanged.

`init_mlp(key, in_features, layers, dtype=float32)` returns an explicit tuple of
`(kernel, bias_or_none)` pairs. It deterministically splits the supplied key once
per layer and keeps no hidden RNG or parameter state. `mlp(inputs, parameters,
layers)` is a pure forward application.

```python
import jax
import jax.numpy as jnp

from microannima import DenseConfig, init_mlp, mlp, relu

layers = (DenseConfig(8, relu), DenseConfig(1))
parameters = init_mlp(jax.random.key(0), 3, layers)
features = jnp.ones((4, 3))

predictions = mlp(features, parameters, layers)
compiled_apply = jax.jit(lambda params, values: mlp(values, params, layers))
compiled_predictions = compiled_apply(parameters, features)
```

An empty layer tuple initializes to `()` and applies as array-converting identity.
Configuration is static Python structure; numerical inputs and the explicit
parameter tree remain compatible with `jax.jit`, `jax.vmap`, and autodiff.

## Regression Losses

`mean_squared_error(predictions, targets)` and
`mean_absolute_error(predictions, targets)` compute a scalar mean across every
input element. Predictions and targets must have exactly the same non-empty
shape, so the losses never broadcast targets implicitly.

Inputs may be real boolean, integer, or floating JAX-compatible values. Both
operands are promoted to JAX's common floating result dtype before subtraction;
complex and non-numeric values are rejected.

```python
import jax
import jax.numpy as jnp

from microannima import mean_absolute_error, mean_squared_error

predictions = jnp.array([[1.0], [3.0]])
targets = jnp.array([[0.0], [2.0]])

mse = mean_squared_error(predictions, targets)
mae = mean_absolute_error(predictions, targets)
prediction_gradient = jax.grad(mean_squared_error)(predictions, targets)
```

Loss application is pure and has no parameters or hidden state. Both functions
support `jax.jit`, per-example `jax.vmap`, and autodiff.

## Regression Metrics

Regression metrics use the explicit `microannima.metrics` namespace so metric
names do not duplicate the existing top-level loss API. MSE and MAE are the
same stateless computations in both roles, so the metric namespace aliases the
existing loss functions rather than copying their formulas. RMSE is the square
root of that shared MSE.

```python
import jax.numpy as jnp

from microannima import metrics

predictions = jnp.array([[1.0], [3.0]])
targets = jnp.array([[0.0], [2.0]])

mse = metrics.mean_squared_error(predictions, targets)
rmse = metrics.root_mean_squared_error(predictions, targets)
mae = metrics.mean_absolute_error(predictions, targets)
```

All three metrics require predictions and targets with exactly the same
non-empty shape and reduce every element to a scalar JAX array. They accept real
boolean, integer, and floating JAX-compatible values, use the loss contract's
common floating promotion before subtraction, and reject complex or non-numeric
inputs. NaN and infinity are not sanitized: they propagate according to JAX
arithmetic. Metric application is pure, stateless, and compatible with
`jax.jit` and per-example `jax.vmap`.

## Optimizers

Optimizers use the explicit `microannima.optimizers` namespace. The stateless
`optimizers.sgd(parameters, gradients, learning_rate)` function performs exactly
one pure update, `parameter - learning_rate * gradient`.

Classical momentum SGD uses two functions and explicit state threading:

- `optimizers.init_momentum_sgd(parameters)` returns the raw velocity pytree,
  initialized with `jnp.zeros_like` for every parameter leaf.
- `optimizers.momentum_sgd(parameters, gradients, state, learning_rate, momentum)`
  returns `(updated_parameters, updated_state)` using exactly these equations for
  each corresponding leaf:

```text
updated_state = momentum * state + gradient
updated_parameter = parameter - learning_rate * updated_state
```

The state has no wrapper, metadata, step counter, or hidden mutable component.
Callers must pass the returned state explicitly to the next update. Neither
optimizer includes schedules, weight decay, Nesterov momentum, dampening, EMA
normalization, batching, or training-loop behavior.

For SGD, parameter and gradient pytrees must have identical structures. For
momentum SGD, parameter, gradient, and state pytrees must all have identical
structures, including the same container types, keys, and `None` nodes. Every
corresponding numerical leaf must have exactly the same shape and a real
floating-point dtype. Initialization applies the same dtype requirement to
parameter leaves. `None` and empty pytrees preserve their structure.

The learning rate must be a real floating-point scalar. Momentum must also be a
real floating-point scalar. Concrete learning rates must be finite and greater
than zero; concrete momentum values must be finite and satisfy
`0 <= momentum < 1`.

```python
import jax
import jax.numpy as jnp

from microannima import optimizers

parameters = {"weight": jnp.array([1.0, -2.0])}
gradients = {"weight": jnp.array([0.25, -0.5])}

updated = optimizers.sgd(parameters, gradients, 0.1)
compiled_update = jax.jit(optimizers.sgd)
compiled_parameters = compiled_update(parameters, gradients, jnp.array(0.1))

state = optimizers.init_momentum_sgd(parameters)
updated, state = optimizers.momentum_sgd(parameters, gradients, state, 0.1, 0.9)
updated, state = optimizers.momentum_sgd(updated, gradients, state, 0.1, 0.9)
```

Initialization preserves each parameter leaf dtype. Updates do not cast results
back: velocity dtypes follow native JAX arithmetic across momentum, state, and
gradient, while updated parameter dtypes follow native arithmetic across the
parameter, learning rate, and updated velocity. Mixed dtypes may therefore change
either output dtype. Numerical NaN or infinity values are not sanitized and
propagate according to JAX arithmetic.

Structure, leaf-shape, and dtype validation remains active while tracing. A
dynamically traced scalar value cannot raise an eager Python range-validation
error without breaking ordinary `jax.jit` and autodiff use, so valid traced
learning-rate and momentum values are caller preconditions. Both update functions
are pure and support `jax.jit`. Momentum SGD remains differentiable through all
floating parameters, gradients, state, learning rate, and momentum; pytree
structure remains static under JAX transformations.

## Synthetic Learning Validation

The public MLP, MSE, and stateless SGD APIs are validated together on a fixed-seed
nonlinear synthetic regression problem. A local JIT-compiled pure learning step,
called 300 times by the test's Python loop, reduces MSE by at least 80% while
keeping every gradient, parameter update, and updated parameter finite; repeating
the complete run from the same key is exactly reproducible. The test does not
claim that the multi-step loop itself is compiled.

This is a focused behavioral test, not a public training API or performance
benchmark. MicroANNima does not yet provide `train_step`, `fit`, datasets,
loaders, batching policy, schedules, or callbacks.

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
