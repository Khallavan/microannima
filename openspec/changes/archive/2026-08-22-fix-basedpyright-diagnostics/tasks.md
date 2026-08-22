# Tasks: Fix BasedPyright Diagnostics

## Review Workload Forecast

| Field | Value |
|-------|-------|
| Estimated changed lines | 280–360 authored additions/deletions |
| 400-line budget risk | Medium |
| Chained PRs recommended | No |
| Suggested split | One bounded PR/work unit; stop before 400 lines |
| Delivery strategy | ask-on-risk |
| Chain strategy | pending |

Decision needed before apply: No
Chained PRs recommended: No
Chain strategy: pending
400-line budget risk: Medium

Scope guard: no global suppression, dependency/config changes, public `ArrayLike` widening, README edits, or generic PyTree redesign. Threat matrix is N/A; no threat RED tests apply.

### Suggested Work Units

| Unit | Goal | Likely PR | Focused test command | Runtime harness | Rollback boundary |
|------|------|-----------|----------------------|-----------------|-------------------|
| 1 | Bounded typing fixes plus regression proofs | PR 1 | `JAX_PLATFORMS=cpu uv run pytest -m "not cuda" tests/test_layers.py tests/test_models.py tests/test_learning.py tests/test_serialization.py tests/test_losses.py tests/test_metrics.py` | `jax.enable_x64(True)` initializer/learning run and atomic-save failure scenario | Revert `src/microannima/{layers.py,models.py,serialization.py}` and the six named tests together; artifacts/dependencies are untouched |

## Phase 1: RED — Behavioral proofs

- [x] 1.1 RED: In `tests/test_losses.py` and `tests/test_metrics.py`, prove string negative inputs still raise `TypeError` after an intentional `object` crossing; run the focused tests before production edits.
- [x] 1.2 RED: Add x64-enabled float32/determinism assertions to `tests/test_layers.py`, `tests/test_models.py`, and `tests/test_learning.py`; retain the existing invalid-dtype cases.
- [x] 1.3 RED: Strengthen `tests/test_serialization.py` round-trip/weights-only and failed-write destination-preservation/temp-cleanup proofs; type-only fixes may have no pytest failure, so record that limitation rather than inventing one.

## Phase 2: GREEN — Exact bounded fixes

- [x] 2.1 GREEN: In `src/microannima/layers.py` and `src/microannima/models.py`, add `_FLOAT32_DTYPE: np.dtype[np.float32] = np.dtype("float32")` and annotate `DTypeLike`/resolved dtypes so `random.uniform` receives known dtype without changing float32, bfloat16, or caller-supplied behavior.
- [x] 2.2 GREEN: In `src/microannima/serialization.py`, add the private recursive `ParameterTree` alias (`Array | None | tuple/list/dict[str, ...]`), `_SaveFile` with the consumed `dict[str, np.ndarray]`/path/metadata contract, a tensor-reader Protocol, validated `object` casts, and one typed `save_file` binding; preserve bytes, exceptions, weights-only semantics, and atomic `os.replace` flow.
- [x] 2.3 GREEN: In `tests/test_learning.py` and `tests/test_serialization.py`, replace confirmed local `Any` with precise dtype/object/return types and mirror the private artifact-writer contract; leave optimizer/training PyTree contracts open.
- [x] 2.4 GREEN: Re-run the focused command and confirm all RED proofs pass, including x64 float32 runtime behavior and serialization compatibility/atomicity.

## Phase 3: REFACTOR — Evidence and scope control

- [x] 3.1 REFACTOR: Simplify private aliases/casts and verify public signatures, generic pytrees, deterministic fixtures, and supported serialization behavior are unchanged.
- [x] 3.2 REFACTOR: Run `JAX_PLATFORMS=cpu uv run pytest -m "not cuda"`, `uv run ruff format --check .`, `uv run ruff check .`, `uv run ty check`, and `uv build`.
- [x] 3.3 CONDITIONAL: BasedPyright is unavailable on PATH; do not install it. Have the user refresh Zed and record exact rule/path/line and remaining counts separately—`ty check` is not BasedPyright proof. Leave extra casts, `jnp.float32` inventory, `Any` sites in `optimizers.py`/`training.py`/`tests/test_training.py`/`tests/test_notebooks.py`, and any PyTree redesign untouched unless Zed evidence and approval authorize a new RED→GREEN→REFACTOR slice.
- [x] 3.4 Count authored additions plus deletions after refactor; stop for approval before 400 lines, and record rollback as reverting the bounded source/test set together with no serialized-file or dependency rollback.

## Bounded Unmanaged Remediation

- [x] R1: Route every current list-to-`ArrayLike` cast in `tests/test_losses.py` through an explicit `object` boundary; `tests/test_losses.py` passes (68 tests).
- [x] R2: Add a focused registered-custom-PyTree test through jitted SGD; the focused test passes (1 test) without production changes.
- [x] R3: Normalize cumulative Strict-TDD RED/GREEN evidence using `✅ Written` and `✅ Passed` while preserving characterization history.
