import jax
import jax.numpy as jnp
import pytest


def test_jax_computes_on_cpu() -> None:
    cpu = jax.devices("cpu")[0]
    values = jax.device_put(jnp.array([1.0, 2.0, 3.0]), cpu)

    result = (values * 2).block_until_ready()

    assert result.device.platform == "cpu"
    assert result.tolist() == [2.0, 4.0, 6.0]


@pytest.mark.cuda
def test_jax_computes_on_cuda() -> None:
    try:
        cuda_devices = jax.devices("gpu")
    except RuntimeError:
        pytest.skip("JAX CUDA backend is unavailable")

    if not cuda_devices:
        pytest.skip("No CUDA device is available")

    values = jax.device_put(jnp.array([[1.0, 2.0], [3.0, 4.0]]), cuda_devices[0])
    result = (values @ values).block_until_ready()

    assert result.device.platform == "gpu"
    assert result.tolist() == [[7.0, 10.0], [15.0, 22.0]]
