# Proposal: Fix BasedPyright Diagnostics

## Intent

Resolve five user-reported development-time diagnostic clusters without changing MicroANNima runtime or public API behavior: intentional negative-test casts, JAX random dtype `Any`, safetensors' partially unknown `save_file`, explicit `Any`, and dynamically exported `jnp.float32` typed as `Any`.

## Scope

### In Scope
- Cast the two confirmed `list[str]` negative-test inputs through `object`, preserving narrow production `ArrayLike` contracts.
- Establish typed float32/dtype boundaries for JAX random initialization and confirmed fixtures, preserving deterministic float32 behavior under JAX x64.
- Isolate safetensors typing behind a private typed callable/`Protocol` adapter.
- Replace confirmed test/serialization-specific explicit `Any` with precise local types; retain generic JAX pytree support.
- Gate unproven line expansion on a Zed BasedPyright refresh because BasedPyright is unavailable on PATH.

### Out of Scope
- Global BasedPyright suppressions; production `ArrayLike` widening; dependency installation or configuration churn.
- README, serialization format/atomicity, runtime/API behavior, or speculative rewriting of every `jnp.float32` reference.
- Narrowing optimizer/training pytree contracts without editor evidence and separate approval.

## Capabilities

### New Capabilities
- `development-type-compatibility`: Source and tests expose precise local typing boundaries that satisfy confirmed BasedPyright diagnostics while preserving runtime contracts.

### Modified Capabilities
- None; `openspec/specs/` has no existing capabilities and no product behavior changes.

## Approach

Fix root clusters rather than individual warnings: use intentional object-crossing casts, typed dtype normalization at JAX calls, a private dependency adapter, and precise boundary types. Keep additional casts, explicit-`Any` sites, and the 35 `jnp.float32` references editor-gated; stop for approval if remediation requires a broader pytree redesign or exceeds 400 changed lines.

## Affected Areas

| Area | Impact | Description |
|---|---|---|
| `src/microannima/layers.py`, `models.py` | Modified | Typed float32/default and random dtype boundaries. |
| `src/microannima/serialization.py` | Modified | Typed safetensors and recursive serialization boundaries; format and atomicity unchanged. |
| `src/microannima/optimizers.py`, `training.py` | Conditional | Editor-confirmed explicit-`Any` handling only; generic pytrees preserved. |
| `tests/test_losses.py`, `test_metrics.py` | Modified | Intentional negative-input object crossings. |
| `tests/test_learning.py`, `test_serialization.py`, `test_training.py`, `test_notebooks.py`, dtype-using tests | Modified/Conditional | Confirmed precise types; expansion requires Zed evidence. |

## Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Dtype changes alter x64 or bfloat16 behavior | Medium | Preserve explicit float32 semantics and focused tests. |
| Types reject custom pytrees | Medium | Keep open generic boundaries; require approval for redesign. |
| Adapter drifts from safetensors 0.8.0 | Low | Match only the consumed callable contract. |
| Editor diagnostics remain | Medium | Refresh Zed and record exact remaining lines before scope expansion. |

## Rollback Plan

Revert the bounded typing changes and adapter together; no data migration or serialized artifact rollback is required.

## Dependencies

- Existing JAX 0.11.0 and safetensors 0.8.0; no installation or config changes.

## Success Criteria

- [ ] All five confirmed diagnostic clusters are resolved or explicitly editor-gated after required Zed refresh.
- [ ] CPU tests, Ruff format/lint, `ty check`, and build pass; runtime/API, deterministic float32/x64 behavior, serialization format/atomicity, and generic pytrees remain unchanged.
- [ ] Authored change stays within the 400-line review budget or stops for approval.
