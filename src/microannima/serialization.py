"""Portable, bounded safetensors serialization for parameter trees."""

import json
import os
import struct
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, cast

import jax
import numpy as np
from jax import Array
from safetensors import SafetensorError, safe_open
from safetensors.numpy import save_file

type ParameterTree = (
    Array
    | None
    | tuple[ParameterTree, ...]
    | list[ParameterTree]
    | dict[str, ParameterTree]
)


class _SaveFile(Protocol):
    def __call__(
        self,
        tensors: dict[str, np.ndarray],
        filename: str | os.PathLike[str],
        *,
        metadata: dict[str, str] | None = None,
    ) -> None: ...


class _TensorReader(Protocol):
    def get_tensor(self, name: str) -> np.ndarray: ...


_save_file = cast(_SaveFile, save_file)

_MAX_HEADER_BYTES = 16 * 1024 * 1024
_MAX_MANIFEST_BYTES = 1024 * 1024
_MAX_DEPTH = 64
_MAX_NODES = 100_000
_MAX_TENSORS = 10_000
_MAX_KEY_BYTES = 4 * 1024
_MAX_RANK = 32
_MAX_I64 = (1 << 63) - 1

_KIND_KEY = "microannima.kind"
_MANIFEST_KEY = "microannima.manifest"
_SCHEMA_KEY = "microannima.schema"
_METADATA_KEYS = {_KIND_KEY, _MANIFEST_KEY, _SCHEMA_KEY}

_DTYPE_TO_CODE = {
    "float16": "F16",
    "bfloat16": "BF16",
    "float32": "F32",
    "float64": "F64",
}
_DTYPE_BYTES = {
    "F16": 2,
    "BF16": 2,
    "F32": 4,
    "F64": 8,
}
_X64_DTYPES = {"F64"}


class SerializationError(Exception):
    """Base class for MicroANNima parameter serialization failures."""


class InvalidParameterTreeError(SerializationError, TypeError):
    """Raised when save input is outside the portable parameter-tree profile."""


class SerializationFormatError(SerializationError, ValueError):
    """Raised when an artifact is malformed or violates the v1 schema."""


class IncompatibleArtifactError(SerializationError):
    """Raised when a valid artifact cannot be represented by this JAX runtime."""


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _invalid_tree(message: str) -> InvalidParameterTreeError:
    return InvalidParameterTreeError(f"invalid parameter tree: {message}")


def _build_manifest(parameters: object) -> tuple[dict[str, np.ndarray], str]:
    tensors: dict[str, np.ndarray] = {}
    nodes = 0

    def visit(value: object, depth: int) -> dict[str, object]:
        nonlocal nodes
        nodes += 1
        if nodes > _MAX_NODES:
            raise _invalid_tree(f"exceeds {_MAX_NODES} manifest nodes")
        if depth > _MAX_DEPTH:
            raise _invalid_tree(f"exceeds maximum depth {_MAX_DEPTH}")

        value_type = type(value)
        if value is None:
            return {"type": "none"}
        if isinstance(value, Array):
            if len(tensors) >= _MAX_TENSORS:
                raise _invalid_tree(f"exceeds {_MAX_TENSORS} tensors")
            if value.ndim > _MAX_RANK:
                raise _invalid_tree(f"tensor rank exceeds {_MAX_RANK}")
            dtype = _DTYPE_TO_CODE.get(str(value.dtype))
            if dtype is None:
                raise _invalid_tree(f"unsupported tensor dtype {value.dtype}")
            name = f"tensor_{len(tensors):06d}"
            host_value = np.asarray(value)
            if not host_value.flags.c_contiguous:
                host_value = np.ascontiguousarray(host_value)
            tensors[name] = host_value
            return {
                "dtype": dtype,
                "name": name,
                "shape": list(value.shape),
                "type": "tensor",
            }
        if value_type is tuple or value_type is list:
            items = cast(tuple[object, ...] | list[object], value)
            return {
                "items": [visit(item, depth + 1) for item in items],
                "type": "tuple" if value_type is tuple else "list",
            }
        if value_type is dict:
            dictionary = cast(dict[object, object], value)
            entries: list[list[object]] = []
            for key in dictionary:
                if type(key) is not str:
                    raise _invalid_tree(
                        "dictionary keys must be exact built-in strings"
                    )
                try:
                    key_size = len(key.encode("utf-8", errors="strict"))
                except UnicodeEncodeError as error:
                    raise _invalid_tree(
                        "dictionary keys must be valid UTF-8"
                    ) from error
                if key_size > _MAX_KEY_BYTES:
                    raise _invalid_tree(
                        f"dictionary key exceeds {_MAX_KEY_BYTES} UTF-8 bytes"
                    )
            keys = cast(list[str], list(dictionary))
            for key in sorted(keys):
                entries.append([key, visit(dictionary[key], depth + 1)])
            return {"items": entries, "type": "dict"}
        if isinstance(value, (tuple, list, dict)):
            raise _invalid_tree(
                "containers must be exact built-in tuple, list, or dict"
            )
        raise _invalid_tree("leaves must be jax.Array or None")

    manifest = _canonical_json(visit(parameters, 0))
    try:
        manifest_size = len(manifest.encode("utf-8", errors="strict"))
    except UnicodeEncodeError as error:
        raise _invalid_tree("manifest must be valid UTF-8") from error
    if manifest_size > _MAX_MANIFEST_BYTES:
        raise _invalid_tree(f"manifest size exceeds {_MAX_MANIFEST_BYTES} bytes")
    return tensors, manifest


def _write_safetensors(
    tensors: dict[str, np.ndarray], path: Path, metadata: dict[str, str]
) -> None:
    _save_file(tensors, path, metadata=metadata)


def save_parameters(parameters: ParameterTree, path: str | os.PathLike[str], /) -> None:
    """Atomically save a portable v1 parameter tree to one safetensors file.

    Supported nodes are exact built-in tuples, lists, string-keyed dictionaries,
    ``None``, and ``jax.Array`` leaves. Validation completes before the destination
    is touched. Filesystem errors are intentionally propagated unchanged.
    """
    tensors, manifest = _build_manifest(parameters)
    metadata = {
        _KIND_KEY: "parameters",
        _MANIFEST_KEY: manifest,
        _SCHEMA_KEY: "1",
    }
    destination = Path(path)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        _write_safetensors(tensors, temporary, metadata)
        os.replace(temporary, destination)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _read_header(path: Path) -> dict[str, object]:
    with path.open("rb") as artifact:
        prefix = artifact.read(8)
        if len(prefix) != 8:
            raise SerializationFormatError("invalid safetensors header prefix")
        header_size = struct.unpack("<Q", prefix)[0]
        if header_size > _MAX_HEADER_BYTES:
            raise SerializationFormatError(
                f"safetensors header exceeds {_MAX_HEADER_BYTES} bytes"
            )
        header_bytes = artifact.read(header_size)
        if len(header_bytes) != header_size:
            raise SerializationFormatError("truncated safetensors header")
    try:
        header_text = header_bytes.decode("utf-8", errors="strict")
        header = json.loads(
            header_text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, ValueError, json.JSONDecodeError) as error:
        raise SerializationFormatError("invalid safetensors header JSON") from error
    if type(header) is not dict:
        raise SerializationFormatError("invalid safetensors header structure")
    return cast(dict[str, object], header)


def _validate_backend(path: Path) -> None:
    try:
        with safe_open(os.fspath(path), framework="numpy"):
            pass
    except SafetensorError as error:
        raise SerializationFormatError("invalid safetensors structure") from error


def _metadata_from_header(header: dict[str, object]) -> dict[str, str]:
    metadata = header.get("__metadata__")
    if type(metadata) is not dict or set(metadata) != _METADATA_KEYS:
        raise SerializationFormatError("invalid MicroANNima metadata")
    if not all(
        type(key) is str and type(value) is str for key, value in metadata.items()
    ):
        raise SerializationFormatError("invalid MicroANNima metadata values")
    return cast(dict[str, str], metadata)


def _parse_manifest(text: str) -> dict[str, object]:
    try:
        encoded = text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise SerializationFormatError("manifest is not valid UTF-8") from error
    if len(encoded) > _MAX_MANIFEST_BYTES:
        raise SerializationFormatError(
            f"manifest size exceeds {_MAX_MANIFEST_BYTES} bytes"
        )
    try:
        manifest = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_json_constant,
        )
    except (ValueError, json.JSONDecodeError) as error:
        raise SerializationFormatError("invalid manifest JSON") from error
    if type(manifest) is not dict or _canonical_json(manifest) != text:
        raise SerializationFormatError("manifest JSON is not canonical")
    return manifest


def _checked_tensor_size(shape: list[object], dtype: str) -> None:
    elements = 1
    for dimension in shape:
        if type(dimension) is not int or dimension < 0:
            raise SerializationFormatError("invalid tensor shape")
        if dimension and elements > _MAX_I64 // dimension:
            raise SerializationFormatError("tensor size exceeds signed 64-bit bounds")
        elements *= dimension
    width = _DTYPE_BYTES[dtype]
    if elements > _MAX_I64 // width:
        raise SerializationFormatError("tensor size exceeds signed 64-bit bounds")


def _validate_manifest(
    manifest: dict[str, object], header: dict[str, object]
) -> dict[str, dict[str, object]]:
    tensor_nodes: dict[str, dict[str, object]] = {}
    nodes = 0

    def visit(node: object, depth: int) -> None:
        nonlocal nodes
        nodes += 1
        if nodes > _MAX_NODES:
            raise SerializationFormatError(f"manifest exceeds {_MAX_NODES} nodes")
        if depth > _MAX_DEPTH:
            raise SerializationFormatError(
                f"manifest exceeds maximum depth {_MAX_DEPTH}"
            )
        if type(node) is not dict or type(node.get("type")) is not str:
            raise SerializationFormatError("invalid manifest node")
        node = cast(dict[str, object], node)
        node_type = node["type"]
        if node_type == "none":
            if set(node) != {"type"}:
                raise SerializationFormatError("invalid none manifest node")
            return
        if node_type in {"tuple", "list"}:
            if set(node) != {"items", "type"} or type(node["items"]) is not list:
                raise SerializationFormatError(f"invalid {node_type} manifest node")
            for item in node["items"]:
                visit(item, depth + 1)
            return
        if node_type == "dict":
            if set(node) != {"items", "type"} or type(node["items"]) is not list:
                raise SerializationFormatError("invalid dict manifest node")
            previous: str | None = None
            for entry in node["items"]:
                if (
                    type(entry) is not list
                    or len(entry) != 2
                    or type(entry[0]) is not str
                ):
                    raise SerializationFormatError("invalid dictionary manifest entry")
                key = entry[0]
                try:
                    key_size = len(key.encode("utf-8", errors="strict"))
                except UnicodeEncodeError as error:
                    raise SerializationFormatError(
                        "invalid UTF-8 dictionary key"
                    ) from error
                if key_size > _MAX_KEY_BYTES:
                    raise SerializationFormatError(
                        f"dictionary key exceeds {_MAX_KEY_BYTES} UTF-8 bytes"
                    )
                if previous is not None and key <= previous:
                    raise SerializationFormatError(
                        "dictionary manifest keys must be unique and sorted"
                    )
                previous = key
                visit(entry[1], depth + 1)
            return
        if node_type == "tensor":
            if set(node) != {"dtype", "name", "shape", "type"}:
                raise SerializationFormatError("invalid tensor manifest node")
            name, dtype, shape = node["name"], node["dtype"], node["shape"]
            if (
                type(name) is not str
                or type(dtype) is not str
                or type(shape) is not list
            ):
                raise SerializationFormatError("invalid tensor manifest declaration")
            if dtype not in _DTYPE_BYTES:
                raise SerializationFormatError(f"unsupported tensor dtype {dtype!r}")
            if len(shape) > _MAX_RANK:
                raise SerializationFormatError(f"tensor rank exceeds {_MAX_RANK}")
            _checked_tensor_size(cast(list[object], shape), dtype)
            if name in tensor_nodes or len(tensor_nodes) >= _MAX_TENSORS:
                raise SerializationFormatError("invalid tensor names or tensor count")
            tensor_nodes[name] = node
            return
        raise SerializationFormatError(f"unknown manifest node type {node_type!r}")

    visit(manifest, 0)
    canonical_names = [f"tensor_{index:06d}" for index in range(len(tensor_nodes))]
    if list(tensor_nodes) != canonical_names:
        raise SerializationFormatError("manifest must use canonical tensor names")
    header_tensors = {
        key: value for key, value in header.items() if key != "__metadata__"
    }
    if set(tensor_nodes) != set(header_tensors):
        raise SerializationFormatError("manifest tensor names do not match artifact")
    for name, node in tensor_nodes.items():
        record = header_tensors[name]
        if type(record) is not dict:
            raise SerializationFormatError("invalid safetensors tensor record")
        if record.get("dtype") != node["dtype"] or record.get("shape") != node["shape"]:
            raise SerializationFormatError(
                f"manifest declaration does not match tensor {name!r}"
            )
    return tensor_nodes


def _materialize_tensor(handle: _TensorReader, name: str) -> np.ndarray:
    return handle.get_tensor(name)


def _reconstruct(
    node: dict[str, object], tensors: Mapping[str, Array]
) -> ParameterTree:
    node_type = node["type"]
    if node_type == "none":
        return None
    if node_type == "tensor":
        return tensors[cast(str, node["name"])]
    items = cast(list[object], node["items"])
    if node_type == "tuple":
        return tuple(
            _reconstruct(cast(dict[str, object], item), tensors) for item in items
        )
    if node_type == "list":
        return [_reconstruct(cast(dict[str, object], item), tensors) for item in items]
    entries = cast(list[list[object]], items)
    return {
        cast(str, key): _reconstruct(cast(dict[str, object], item), tensors)
        for key, item in entries
    }


def load_parameters(path: str | os.PathLike[str], /) -> ParameterTree:
    """Load a portable v1 parameter tree with every array placed on CPU.

    The file is structurally and semantically validated within fixed metadata
    bounds before any tensor is materialized. Filesystem errors are intentionally
    propagated unchanged.
    """
    source = Path(path)
    header = _read_header(source)
    _validate_backend(source)
    metadata = _metadata_from_header(header)
    if metadata[_KIND_KEY] != "parameters":
        raise IncompatibleArtifactError("artifact kind is not parameters")
    if metadata[_SCHEMA_KEY] != "1":
        raise IncompatibleArtifactError(
            f"unsupported parameter schema {metadata[_SCHEMA_KEY]!r}"
        )
    manifest = _parse_manifest(metadata[_MANIFEST_KEY])
    tensor_nodes = _validate_manifest(manifest, header)
    if not jax.config.jax_enable_x64:
        incompatible = sorted(
            name for name, node in tensor_nodes.items() if node["dtype"] in _X64_DTYPES
        )
        if incompatible:
            raise IncompatibleArtifactError(
                "artifact requires JAX X64 for tensors: " + ", ".join(incompatible)
            )

    cpu = jax.devices("cpu")[0]
    tensors: dict[str, Array] = {}
    try:
        with safe_open(os.fspath(source), framework="numpy") as handle:
            for name in sorted(tensor_nodes):
                value = jax.device_put(_materialize_tensor(handle, name), cpu)
                if value.device != cpu:
                    raise IncompatibleArtifactError(
                        f"tensor {name!r} could not be placed on the requested CPU"
                    )
                tensors[name] = value
    except SafetensorError as error:
        raise SerializationFormatError("invalid safetensors tensor payload") from error
    return _reconstruct(manifest, tensors)


__all__ = [
    "IncompatibleArtifactError",
    "InvalidParameterTreeError",
    "SerializationError",
    "SerializationFormatError",
    "load_parameters",
    "save_parameters",
]
