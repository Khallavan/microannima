# MicroANNima

MicroANNima is an educational JAX microframework for learning how functional
neural-network building blocks fit together through explicit parameters, pure
Dense MLP composition, losses, metrics, and optimizers.

## Install

MicroANNima is available only from a local repository checkout; it is not
published to a package index.

For development, clone the repository and create the default CPU-compatible
environment:

```bash
git clone <repository-url>
cd ann-microframework
uv sync
```

From an existing local checkout, install the package into the current
environment:

```bash
uv pip install .
```

For editable development instead:

```bash
uv pip install -e .
```

On a supported Linux system with an NVIDIA GPU and compatible driver, install
the optional CUDA 13 environment and verify it:

```bash
uv sync --extra cuda
uv run python -c "import jax; print(jax.devices())"
uv run pytest -m cuda
```

## Learn XOR

This complete example initializes a small MLP, differentiates its loss, and
updates its explicit parameter tree in a plain Python loop:

```python
import jax
import jax.numpy as jnp

from microannima import DenseConfig, init_mlp, mlp, mse, optimizers, tanh

inputs = jnp.array(
    [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
    dtype=jnp.float32,
)
targets = jnp.array([[0.0], [1.0], [1.0], [0.0]], dtype=jnp.float32)

layers = (DenseConfig(2, tanh), DenseConfig(1))
parameters = init_mlp(jax.random.key(0), 2, layers)
initial_parameters = parameters
learning_rate = jnp.float32(0.1)


def loss(current_parameters):
    predictions = mlp(inputs, current_parameters, layers)
    return mse(predictions, targets)


loss_and_grad = jax.jit(jax.value_and_grad(loss))
initial_loss = loss(parameters)
assert bool(jnp.isfinite(initial_loss))

for _ in range(300):
    step_loss, gradients = loss_and_grad(parameters)
    assert bool(jnp.isfinite(step_loss))
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(gradients))

    parameters = optimizers.sgd(parameters, gradients, learning_rate)
    assert all(
        bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(parameters)
    )

final_loss = loss(parameters)
predictions = mlp(inputs, parameters, layers)
thresholded = (predictions >= 0.5).astype(jnp.int32)

assert not bool(
    jax.tree.all(jax.tree.map(jnp.array_equal, initial_parameters, parameters))
)
assert bool(jnp.isfinite(final_loss))
assert float(final_loss) <= 0.20 * float(initial_loss)
assert bool(jnp.array_equal(thresholded, targets.astype(jnp.int32)))

print(f"Initial MSE: {float(initial_loss)}")
print(f"Final MSE:   {float(final_loss)}")
print(f"Outputs:     {predictions.ravel().tolist()}")
print(f"Predictions: {thresholded.ravel().tolist()}")
```

Expected CPU output:

```text
Initial MSE: 0.7155490517616272
Final MSE:   0.00500341784209013
Outputs:     [0.045679956674575806, 0.9411110877990723, 0.939363956451416, 0.1038382351398468]
Predictions: [0, 1, 1, 0]
```

## Capabilities

| Area | Available building blocks |
|---|---|
| Activations | Identity/linear, sigmoid, tanh, ReLU, GELU, and SiLU/Swish |
| Losses | Scalar MSE/MAE, stable BCE with logits for exact-shape hard-binary targets, and stable multiclass cross-entropy with integer class indices |
| Models | Functional Dense layers and explicit Dense MLP composition |
| Portability | Versioned safetensors parameter save/load with exact built-in tree reconstruction |
| Evaluation | Named one-batch metrics and sample-weighted aggregation over generic batch iterables |
| Optimization | Stateless SGD and explicit-state momentum SGD |
| Prediction | Pure model outputs for one generic features batch |
| Training | Pure one-batch SGD, sample-weighted epochs, and repeatable multi-epoch fit over factory-provided batch iterables |
| JAX integration | Explicit PRNG keys, pytrees, autodiff, JIT, and vectorization |

Detailed behavioral contracts live beside the implementation in source
docstrings and tests.

## Educational notebooks

| Notebook | Learning outcome |
|---|---|
| [XOR quickstart](notebooks/01_xor_quickstart.ipynb) | Train, evaluate, and predict with an MLP while keeping parameters and initialization explicit. |
| [Nonlinear regression](notebooks/02_nonlinear_regression.ipynb) | Fit noisy `sin(x)` data, compare regression metrics, and round-trip portable parameters. |
| [Binary classification](notebooks/03_binary_classification.ipynb) | Train from raw logits with stable binary cross-entropy, then convert logits into held-out class decisions. |
| [Iris multiclass classification](notebooks/04_iris_multiclass_classification.ipynb) | Prevent preprocessing leakage and train three-class logits with integer labels and multiclass cross-entropy. |

## Portable parameters

`save_parameters` writes one safetensors file atomically, and `load_parameters`
reconstructs exact built-in tuple, list, string-keyed dictionary, and `None`
nodes with `jax.Array` leaves. Loaded arrays are always placed explicitly on the
first CPU device, independent of the device used by the caller.

Parameter leaves must use `float16` (`F16`), `bfloat16` (`BF16`), `float32`
(`F32`), or `float64` (`F64`). Loading `F64` requires JAX X64 support.

The format avoids executable deserialization and bounds header and manifest
parsing. It does not limit the payload size of otherwise valid tensors and is
not a sandbox for untrusted storage. Portable parameter files contain weights
only: model configuration, callables, optimizer state, PRNG keys, and training
progress are outside this format and require a separate checkpoint contract.

## Scope and limitations

MicroANNima is educational and early-stage, currently focused on Dense MLPs. Its
iterable training and evaluation are Python orchestration outside `jax.jit`;
one-batch primitives remain JIT-compatible. It has no evaluation-integrated fit,
iterable prediction, or data pipeline and is not production-ready.

## Development and verification

```bash
uv run ruff format --check .
uv run ruff check .
uv run ty check
uv run pytest
```

## License

MicroANNima is licensed under the [MIT License](LICENSE).
