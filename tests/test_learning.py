import jax
import jax.numpy as jnp

from microannima import DenseConfig, init_mlp, mean_squared_error, mlp, optimizers, tanh


def test_mlp_learns_deterministic_synthetic_regression_under_jit() -> None:
    data_key = jax.random.key(19)
    initialization_key = jax.random.key(23)
    features = jax.random.uniform(
        data_key, (64, 2), dtype=jnp.float32, minval=-1.0, maxval=1.0
    )
    targets = (
        1.25 * jnp.square(features[:, 0])
        - 0.75 * features[:, 1]
        + 0.5 * jnp.sin(2.0 * features[:, 0] * features[:, 1])
    )[:, None]
    assert features.dtype == jnp.float32
    assert targets.dtype == jnp.float32

    layers = (DenseConfig(8, tanh), DenseConfig(1))
    learning_rate = jnp.float32(0.05)
    steps = 300

    def loss(parameters):
        return mean_squared_error(mlp(features, parameters, layers), targets)

    def all_finite(tree):
        return jnp.all(
            jnp.stack([jnp.all(jnp.isfinite(value)) for value in jax.tree.leaves(tree)])
        )

    def learning_step(parameters, rate):
        step_loss, gradients = jax.value_and_grad(loss)(parameters)
        updated_parameters = optimizers.sgd(parameters, gradients, rate)
        parameter_updates = jax.tree.map(
            lambda updated, previous: updated - previous,
            updated_parameters,
            parameters,
        )
        return updated_parameters, step_loss, gradients, parameter_updates

    compiled_step = jax.jit(learning_step)

    def train():
        parameters = init_mlp(initialization_key, 2, layers)
        initial_loss, initial_gradients = jax.value_and_grad(loss)(parameters)
        all_steps_finite = jnp.bool_(True)
        for _ in range(steps):
            parameters, step_loss, gradients, parameter_updates = compiled_step(
                parameters, learning_rate
            )
            all_steps_finite &= (
                jnp.isfinite(step_loss)
                & all_finite(gradients)
                & all_finite(parameter_updates)
                & all_finite(parameters)
            )

        final_parameters = parameters
        final_loss, final_gradients = jax.value_and_grad(loss)(final_parameters)
        return (
            initial_loss,
            initial_gradients,
            final_loss,
            final_gradients,
            final_parameters,
            all_steps_finite,
        )

    first = train()
    second = train()
    (
        initial_loss,
        initial_gradients,
        final_loss,
        final_gradients,
        final_parameters,
        all_steps_finite,
    ) = first

    assert bool(jnp.isfinite(initial_loss))
    assert bool(jnp.isfinite(final_loss))
    assert all_finite(initial_gradients)
    assert all_finite(final_gradients)
    assert all_finite(final_parameters)
    assert bool(all_steps_finite)
    assert float(final_loss) <= 0.20 * float(initial_loss)
    assert jax.tree.all(jax.tree.map(jnp.array_equal, first, second))
