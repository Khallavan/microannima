# Design: Fix BasedPyright Diagnostics

## Technical Approach

Resolve the five reported clusters at their narrowest truthful boundaries: tests explicitly cross invalid values through `object`; dtype specifications become statically known before JAX calls; safetensors is bound to a private consumed-call contract; and serialization/test structures receive precise local types. Runtime values, public accepted inputs, generic training pytrees, artifact bytes, and atomic replacement remain unchanged. Unconfirmed editor lines are evidence gates, not implementation scope.

## Architecture Decisions

| Option | Tradeoff | Decision and rationale |
|---|---|---|
| Widen `ArrayLike`, suppress, or cross through `object` | Widening lies about production support; suppression hides evidence | In `tests/test_losses.py` and `tests/test_metrics.py`, use `invalid: object = [name]` (or equivalent) then `cast(ArrayLike, invalid)`. This documents intentional runtime-invalid input while retaining narrow public signatures. |
| Keep dynamic `jnp.float32`, use strings, or use typed NumPy dtype objects | Strings/default replacement can obscure intent; dynamic exports trigger `Any` | Define private `_FLOAT32_DTYPE: np.dtype[np.float32] = np.dtype("float32")` in `layers.py`, `models.py`, and confirmed deterministic fixtures. Use it as the `DTypeLike` default/input and annotate `resolved_dtype: np.dtype[...]` at `jnp.dtype` boundaries. This preserves explicit float32 under x64; bfloat16 and caller-supplied dtypes still flow through normalization. |
| Suppress safetensors unknowns or isolate one call shape | Suppression leaks dependency incompleteness | Define private `_SaveFile` `Protocol` with the consumed `(dict[str, np.ndarray], str | os.PathLike[str], *, metadata: dict[str, str] | None) -> None` contract and bind `save_file` once via `cast`. Mirror this private boundary in the independent `_artifact` test helper. No wrapper changes exceptions or arguments. |
| Replace every `Any` or type only bounded structures | Global replacement could reject custom JAX pytrees | Give serialization its documented recursive alias (`Array | None | tuple/list/dict[str, ...]`), use `object` plus validated casts for decoded JSON, typed shape lists, and a private tensor-reader `Protocol`. Replace confirmed test-only `Any` with `DTypeLike`, `object`, or `NoReturn`. Leave `optimizers.PyTree` and `training.PyTree` open and unchanged. |
| Edit inventory candidates or require editor evidence | Speculative edits expand risk without proof | Do not edit additional casts, the remaining `jnp.float32` inventory, `tests/test_training.py`, or `tests/test_notebooks.py` unless a Zed refresh identifies exact rule and line. No suppression is permitted. |

## Data Flow

```text
typed dtype spec -> jnp.dtype validation -> init_mlp -> init_dense -> random.uniform
ParameterTree -> manifest/tensors -> typed save_file -> temporary -> os.replace
artifact -> validated JSON/safe_open -> typed tensor reader -> ParameterTree
```

## File Changes

| File | Action | Description |
|---|---|---|
| `src/microannima/layers.py` | Modify | Typed float32 default and resolved random dtype. |
| `src/microannima/models.py` | Modify | Matching default and forwarding boundary. |
| `src/microannima/serialization.py` | Modify | Recursive serialization types and private safetensors Protocols. |
| `tests/test_losses.py`, `tests/test_metrics.py` | Modify | Two confirmed `object` crossings only. |
| `tests/test_learning.py` | Modify | Typed deterministic float32 specs and x64 assertion. |
| `tests/test_layers.py`, `tests/test_models.py` | Modify | Float32/x64 regression coverage. |
| `tests/test_serialization.py` | Modify | Typed save helper, dtype parameters, round-trip/atomic regressions. |

## Interfaces / Contracts

All new aliases, constants, and Protocols are private. Public signatures retain `DTypeLike`, `ArrayLike`, and existing parameter-tree behavior. Serialization remains the existing exact built-in-container, `Array | None` profile; optimizer/training continue accepting arbitrary valid JAX pytrees.

## Testing Strategy

| Layer | RED then GREEN evidence |
|---|---|
| Unit | Add x64-enabled default `init_dense`/`init_mlp` float32 assertions; retain invalid-input rejection and dtype cases. |
| Integration | Preserve deterministic learning equality and serialization round-trip, weights-only metadata, failure cleanup, and destination atomicity. |
| Automated | Run `JAX_PLATFORMS=cpu uv run pytest -m "not cuda"`, Ruff format/lint, `uv run ty check`, and `uv build`. |
| Editor | Refresh Zed/BasedPyright after automated checks; record exact rule/path/line and zero/remaining counts. `ty` is not BasedPyright evidence. Any newly confirmed root-cluster expansion requires approval before edits. |

## Threat Matrix

N/A — no routing, shell, subprocess, VCS/PR automation, executable-file classification, or process-integration boundary is introduced.

## Migration / Rollout and Rollback

No migration required. Deliver as one bounded change under 400 lines. Roll back the typing constants, Protocol bindings, and associated tests together; serialized files and dependencies require no rollback.

## Open Questions

None blocking. Editor-gated lines remain deliberately unresolved until Zed supplies evidence.
