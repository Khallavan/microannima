import json
import struct
from pathlib import Path
from typing import Protocol, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from jax.typing import DTypeLike
from safetensors.numpy import save_file

import microannima.serialization as serialization
from microannima import (
    IncompatibleArtifactError,
    InvalidParameterTreeError,
    SerializationError,
    SerializationFormatError,
    load_parameters,
    save_parameters,
)


class _SaveFile(Protocol):
    def __call__(
        self,
        tensors: dict[str, np.ndarray],
        filename: str | Path,
        *,
        metadata: dict[str, str] | None = None,
    ) -> None: ...


_save_file = cast(_SaveFile, save_file)


def _metadata(path: Path) -> dict[str, str]:
    with path.open("rb") as artifact:
        header_size = struct.unpack("<Q", artifact.read(8))[0]
        header = json.loads(artifact.read(header_size))
    return header["__metadata__"]


def _artifact(
    path: Path,
    *,
    tensors: dict[str, np.ndarray] | None = None,
    manifest: str = '{"type":"none"}',
    kind: str = "parameters",
    schema: str = "1",
    extra_metadata: dict[str, str] | None = None,
) -> None:
    metadata = {
        "microannima.kind": kind,
        "microannima.manifest": manifest,
        "microannima.schema": schema,
        **(extra_metadata or {}),
    }
    _save_file(tensors or {}, path, metadata=metadata)


def test_round_trip_preserves_exact_builtin_containers_and_jax_leaves(
    tmp_path: Path,
) -> None:
    parameters = (
        {"bias": None, "kernel": jnp.arange(6, dtype=jnp.float32).reshape(2, 3)},
        [jnp.array([0.0, 1.0], dtype=jnp.float16), ()],
    )

    save_parameters(
        cast(serialization.ParameterTree, parameters),
        tmp_path / "parameters.safetensors",
    )
    result = cast(
        tuple[dict[str, Array | None], list[Array | tuple[()]]],
        load_parameters(tmp_path / "parameters.safetensors"),
    )

    assert type(result) is tuple
    assert type(result[0]) is dict
    assert list(result[0]) == ["bias", "kernel"]
    assert result[0]["bias"] is None
    assert type(result[1]) is list
    assert type(result[1][1]) is tuple
    assert isinstance(result[0]["kernel"], Array)
    assert result[0]["kernel"].tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    assert cast(Array, result[1][0]).tolist() == [0.0, 1.0]
    assert _metadata(tmp_path / "parameters.safetensors") == {
        "microannima.kind": "parameters",
        "microannima.manifest": (
            '{"items":[{"items":[["bias",{"type":"none"}],["kernel",'
            + '{"dtype":"F32","name":"tensor_000000","shape":[2,3],'
            + '"type":"tensor"}]],"type":"dict"},{"items":[{"dtype":"F16",'
            + '"name":"tensor_000001","shape":[2],"type":"tensor"},{"items":[],'
            + '"type":"tuple"}],"type":"list"}],"type":"tuple"}'
        ),
        "microannima.schema": "1",
    }


def test_manifest_is_canonical_and_dictionary_order_is_deterministic(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.safetensors"
    second = tmp_path / "second.safetensors"

    save_parameters({"z": None, "a": jnp.array([1, 2], dtype=jnp.float32)}, first)
    save_parameters({"a": jnp.array([1, 2], dtype=jnp.float32), "z": None}, second)

    expected = (
        '{"items":[["a",{"dtype":"F32","name":"tensor_000000",'
        + '"shape":[2],"type":"tensor"}],["z",{"type":"none"}]],'
        + '"type":"dict"}'
    )
    assert _metadata(first) == {
        "microannima.kind": "parameters",
        "microannima.manifest": expected,
        "microannima.schema": "1",
    }
    assert _metadata(second)["microannima.manifest"] == expected


@pytest.mark.parametrize(
    "dtype",
    [jnp.float16, jnp.bfloat16, jnp.float32],
)
def test_round_trip_preserves_supported_dtypes(
    dtype: DTypeLike, tmp_path: Path
) -> None:
    value = jnp.array([0, 1], dtype=dtype)

    save_parameters(value, tmp_path / "dtype.safetensors")
    result = cast(Array, load_parameters(tmp_path / "dtype.safetensors"))

    assert result.dtype == value.dtype
    assert result.tolist() == value.tolist()


def test_round_trip_preserves_float64_when_x64_is_enabled(tmp_path: Path) -> None:
    with jax.enable_x64(True):
        value = jnp.array([0, 1], dtype=jnp.float64)
        save_parameters(value, tmp_path / "x64-dtype.safetensors")

        result = cast(Array, load_parameters(tmp_path / "x64-dtype.safetensors"))

    assert result.dtype == value.dtype
    assert result.tolist() == value.tolist()


@pytest.mark.parametrize("dtype", [jnp.bool, jnp.int32, jnp.uint32, jnp.complex64])
def test_save_rejects_unsupported_parameter_dtypes(
    dtype: DTypeLike, tmp_path: Path
) -> None:
    value = jnp.array([0, 1], dtype=dtype)

    with pytest.raises(InvalidParameterTreeError, match="unsupported tensor dtype"):
        save_parameters(value, tmp_path / "unsupported-dtype.safetensors")


@pytest.mark.parametrize(
    ("code", "value"),
    [
        ("BOOL", np.array([False, True], dtype=np.bool_)),
        ("I32", np.array([0, 1], dtype=np.int32)),
        ("U32", np.array([0, 1], dtype=np.uint32)),
        ("C64", np.array([0, 1], dtype=np.complex64)),
    ],
)
def test_load_rejects_unsupported_parameter_dtypes_before_materialization(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    code: str,
    value: np.ndarray,
) -> None:
    path = tmp_path / "unsupported-dtype.safetensors"
    manifest = (
        f'{{"dtype":"{code}","name":"tensor_000000","shape":[2],"type":"tensor"}}'
    )
    _artifact(path, tensors={"tensor_000000": value}, manifest=manifest)
    monkeypatch.setattr(
        serialization,
        "_materialize_tensor",
        lambda *_: pytest.fail("unsupported tensor materialized"),
    )

    with pytest.raises(SerializationFormatError, match="unsupported tensor dtype"):
        load_parameters(path)


def test_load_places_every_array_on_the_first_cpu_device(tmp_path: Path) -> None:
    path = tmp_path / "parameters.safetensors"
    save_parameters([jnp.ones((2,)), jnp.zeros((1,))], path)

    result = load_parameters(path)

    cpu = jax.devices("cpu")[0]
    assert all(leaf.device == cpu for leaf in jax.tree.leaves(result))


def test_empty_and_metadata_only_trees_round_trip(tmp_path: Path) -> None:
    for index, parameters in enumerate((None, (), [], {})):
        path = tmp_path / f"empty-{index}.safetensors"
        save_parameters(parameters, path)

        result = load_parameters(path)

        assert type(result) is type(parameters)
        assert result == parameters


@pytest.mark.parametrize(
    "parameters",
    [np.array([1.0]), 1.0, {1: jnp.ones(())}, {"value": object()}],
)
def test_save_rejects_nonportable_parameter_trees(
    parameters: object, tmp_path: Path
) -> None:
    with pytest.raises(InvalidParameterTreeError):
        save_parameters(
            cast(serialization.ParameterTree, parameters),
            tmp_path / "parameters.safetensors",
        )


def test_save_rejects_custom_pytree_containers(tmp_path: Path) -> None:
    class CustomList(list[object]):
        pass

    with pytest.raises(InvalidParameterTreeError, match="exact built-in"):
        save_parameters(
            cast(serialization.ParameterTree, CustomList([jnp.ones(())])),
            tmp_path / "parameters.safetensors",
        )


@pytest.mark.parametrize(
    ("limit", "value", "message"),
    [
        ("_MAX_DEPTH", [[None]], "depth"),
        ("_MAX_NODES", [None, None], "nodes"),
        ("_MAX_TENSORS", [jnp.ones(()), jnp.ones(())], "tensors"),
        ("_MAX_KEY_BYTES", {"long": None}, "key"),
        ("_MAX_RANK", jnp.ones((1, 1)), "rank"),
    ],
)
def test_save_enforces_structural_limits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    limit: str,
    value: object,
    message: str,
) -> None:
    monkeypatch.setattr(serialization, limit, 1)

    with pytest.raises(InvalidParameterTreeError, match=message):
        save_parameters(
            cast(serialization.ParameterTree, value),
            tmp_path / "parameters.safetensors",
        )


def test_load_rejects_oversized_header_before_backend_parsing(tmp_path: Path) -> None:
    path = tmp_path / "oversized.safetensors"
    path.write_bytes(struct.pack("<Q", serialization._MAX_HEADER_BYTES + 1))

    with pytest.raises(SerializationFormatError, match="header"):
        load_parameters(path)


def test_load_enforces_manifest_size_and_structure_limits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    oversized = tmp_path / "oversized-manifest.safetensors"
    _artifact(oversized, manifest='{"type":"none"} ')
    monkeypatch.setattr(serialization, "_MAX_MANIFEST_BYTES", 15)

    with pytest.raises(SerializationFormatError, match="manifest size"):
        load_parameters(oversized)

    nested = tmp_path / "nested.safetensors"
    _artifact(
        nested,
        manifest=(
            '{"items":[{"items":[{"type":"none"}],"type":"list"}],"type":"list"}'
        ),
    )
    monkeypatch.setattr(serialization, "_MAX_MANIFEST_BYTES", 1024)
    monkeypatch.setattr(serialization, "_MAX_DEPTH", 1)

    with pytest.raises(SerializationFormatError, match="depth"):
        load_parameters(nested)


def test_schema_validation_precedes_manifest_validation(tmp_path: Path) -> None:
    path = tmp_path / "wrong-schema.safetensors"
    _artifact(path, schema="2", manifest="not-json")

    with pytest.raises(IncompatibleArtifactError, match="schema"):
        load_parameters(path)


def test_manifest_validation_precedes_tensor_binding(tmp_path: Path) -> None:
    path = tmp_path / "malformed-manifest.safetensors"
    _artifact(path, tensors={"unbound": np.ones(())}, manifest="not-json")

    with pytest.raises(SerializationFormatError, match="manifest JSON"):
        load_parameters(path)


@pytest.mark.parametrize(
    "manifest",
    [
        '{"dtype":"F32","name":"missing","shape":[1],"type":"tensor"}',
        '{"dtype":"F32","name":"actual","shape":[2],"type":"tensor"}',
        '{"dtype":"F16","name":"actual","shape":[1],"type":"tensor"}',
    ],
)
def test_load_rejects_tensor_binding_shape_and_dtype_mismatches(
    manifest: str, tmp_path: Path
) -> None:
    path = tmp_path / "mismatch.safetensors"
    _artifact(
        path, tensors={"actual": np.ones((1,), dtype=np.float32)}, manifest=manifest
    )

    with pytest.raises(SerializationFormatError):
        load_parameters(path)


def test_load_rejects_consistently_bound_noncanonical_tensor_name(
    tmp_path: Path,
) -> None:
    path = tmp_path / "noncanonical-name.safetensors"
    manifest = '{"dtype":"F32","name":"foo","shape":[1],"type":"tensor"}'
    _artifact(path, tensors={"foo": np.ones((1,), dtype=np.float32)}, manifest=manifest)

    with pytest.raises(SerializationFormatError, match="canonical tensor names"):
        load_parameters(path)


def test_x64_incompatibility_is_rejected_before_materialization(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "x64.safetensors"
    manifest = '{"dtype":"F64","name":"tensor_000000","shape":[1],"type":"tensor"}'
    _artifact(
        path,
        tensors={"tensor_000000": np.ones((1,), dtype=np.float64)},
        manifest=manifest,
    )
    monkeypatch.setattr(
        serialization,
        "_materialize_tensor",
        lambda *_: pytest.fail("tensor materialized before X64 compatibility check"),
    )

    with jax.enable_x64(False):
        with pytest.raises(IncompatibleArtifactError, match="X64"):
            load_parameters(path)


def test_load_rejects_unexpected_metadata_and_malformed_safetensors(
    tmp_path: Path,
) -> None:
    extra = tmp_path / "extra-metadata.safetensors"
    _artifact(extra, extra_metadata={"user": "data"})

    with pytest.raises(SerializationFormatError, match="metadata"):
        load_parameters(extra)

    malformed = tmp_path / "malformed.safetensors"
    malformed_header = b'{"tensor":{}}'
    malformed.write_bytes(struct.pack("<Q", len(malformed_header)) + malformed_header)

    with pytest.raises(SerializationFormatError, match="safetensors"):
        load_parameters(malformed)


def test_exception_hierarchy_is_public_and_filesystem_errors_propagate(
    tmp_path: Path,
) -> None:
    assert issubclass(InvalidParameterTreeError, (SerializationError, TypeError))
    assert issubclass(SerializationFormatError, (SerializationError, ValueError))
    assert issubclass(IncompatibleArtifactError, SerializationError)

    with pytest.raises(FileNotFoundError):
        load_parameters(tmp_path / "missing.safetensors")

    missing_parent = tmp_path / "missing" / "parameters.safetensors"
    with pytest.raises(FileNotFoundError):
        save_parameters(jnp.ones(()), missing_parent)


def test_atomic_save_preserves_destination_and_cleans_temporary_file_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    destination = tmp_path / "parameters.safetensors"
    destination.write_bytes(b"existing")

    def fail_after_write(
        tensors: dict[str, np.ndarray], path: Path, metadata: dict[str, str]
    ) -> None:
        del tensors, metadata
        path.write_bytes(b"partial")
        raise OSError("write failed")

    monkeypatch.setattr(serialization, "_write_safetensors", fail_after_write)

    with pytest.raises(OSError, match="write failed"):
        save_parameters(jnp.ones(()), destination)

    assert destination.read_bytes() == b"existing"
    assert list(tmp_path.iterdir()) == [destination]


def test_save_validation_failure_does_not_touch_existing_destination(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "parameters.safetensors"
    destination.write_bytes(b"existing")

    with pytest.raises(InvalidParameterTreeError):
        save_parameters(cast(serialization.ParameterTree, np.ones(())), destination)

    assert destination.read_bytes() == b"existing"
