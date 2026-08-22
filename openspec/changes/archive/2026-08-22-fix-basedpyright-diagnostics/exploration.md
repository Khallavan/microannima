## Exploration: fix-basedpyright-diagnostics

### Current State

MicroANNima exposes JAX numerical inputs as `jax.typing.ArrayLike` and keeps
runtime validation at the numerical boundaries. JAX 0.11.0 defines `ArrayLike`
as `Array | numpy.ndarray | StaticScalar`; arbitrary Python sequences and string
data are intentionally excluded. The two negative tests therefore exercise a
real runtime/static boundary rather than an incorrect production annotation.

The repository has no BasedPyright executable or project BasedPyright/Pyright
configuration. The installed environment contains JAX 0.11.0 and safetensors
0.8.0. `uv run ty check` passes, but that is not evidence that the
editor-specific BasedPyright diagnostics are resolved. The JAX and safetensors
source/stubs explain the reported shapes: JAX dynamically re-exports scalar
constructors such as `jnp.float32`, and safetensors has a typed-but-partial
Python boundary. `openspec/specs/` is empty, so this artifact is exploratory
input for the proposal rather than a delta against an existing product spec.

#### Warning inventory: proven locations and editor-only uncertainty

| Diagnostic | Proven locations | Root-cause cluster and finding |
|---|---|---|
| Invalid/non-overlapping `list[str]` to `ArrayLike` cast | `tests/test_losses.py:104`; `tests/test_metrics.py:93` | **Intentional negative-test boundary.** The test must pass a string list far enough to prove runtime rejection, while JAX's static `ArrayLike` deliberately excludes lists. Use one narrow intermediate `object` boundary, not a production contract change or suppression. |
| `Argument type is Any` for `uniform(dtype=...)` | `src/microannima/layers.py:84-90`; `tests/test_learning.py:10-12`; `src/microannima/models.py:65-85` carries the same normalized dtype into `init_dense` but has no direct `uniform` call | **JAX dtype boundary.** `jax.random.uniform` is annotated with `DTypeLikeFloat`, but JAX aliases that to `DTypeLike`; the concrete `jnp.float32` export is dynamically created and may be seen as `Any`. The exact diagnostic line still requires an editor refresh. |
| `save_file` partially unknown | `src/microannima/serialization.py:15,156-159`; `tests/test_serialization.py:11,31-46` | **Partially typed dependency boundary.** `safetensors.numpy.save_file` has a source signature, but uses incomplete generic annotations and calls into generated `safetensors` stubs with untyped methods/parameters. Type the local boundary once with a private callable/Protocol rather than suppressing all unknown dependency diagnostics. |
| `Type Any is not allowed` | Explicit uses: `src/microannima/serialization.py:17,274,304,386,390`; `src/microannima/optimizers.py:10`; `src/microannima/training.py:13`; `tests/test_serialization.py:97,119`; `tests/test_training.py:22,81`; `tests/test_notebooks.py:30` | **Dynamic-structure typing.** Test-only values can use `object`, `DTypeLike`, `NoReturn`, or a precise namespace type. Serialization can model its documented recursive parameter tree and foreign handle with local types. Generic optimizer/training pytrees are deliberately open because JAX has no public precise `PyTree` value alias; replacing those aliases is an API-typing decision, not an automatic cleanup. Exact BasedPyright rule/locations are unverified. |
| `Type of float32 is Any` | `src/microannima/layers.py:65`; `src/microannima/models.py:50`; test references at `tests/test_activations.py:62,132,181,190` (two references on line 190), `tests/test_layers.py:18,23,24,58,59`, `tests/test_learning.py:11,18,19,22`, `tests/test_losses.py:56,57,61,190,409,410,411,413` (two references on line 413), `tests/test_optimizers.py:123,126,139,140,199,406`, and `tests/test_serialization.py:53,77,78,95` | **Same JAX dynamic scalar-export cluster.** There are 35 source references, but the user supplied no editor line map for which references are actually diagnosed. Prefer typed NumPy scalar/dtype aliases or explicit dtype strings at affected boundaries; do not mass-rewrite every reference without editor confirmation. |

The source also contains additional list-to-`ArrayLike` casts in
`tests/test_losses.py:131-132,322-323,547-549` and
`tests/test_metrics.py:128-129`. They are analogous candidates, but are not
part of the user-confirmed diagnostic set; their status must be checked in Zed
before expanding scope.

### Affected Areas

- `src/microannima/layers.py` — default dtype and the only production
  `jax.random.uniform` call; keep the Glorot initializer and public behavior
  unchanged while making the dtype boundary statically explicit.
- `src/microannima/models.py` — repeats the default dtype and forwards the
  normalized dtype to `init_dense`; it should follow the same local convention
  without widening the model API.
- `src/microannima/serialization.py` — owns the production safetensors write
  boundary, the documented parameter-tree profile, JSON manifest values, and
  the untyped `safe_open` handle.
- `src/microannima/optimizers.py` and `src/microannima/training.py` — contain
  deliberate open `PyTree = Any` aliases. They are a shared root class for
  explicit-`Any` diagnostics, but changing them requires preserving generic
  JAX pytree behavior and should be an explicit design decision.
- `tests/test_losses.py` and `tests/test_metrics.py` — preserve the two
  runtime-rejection tests while making the intentional static boundary clear.
- `tests/test_learning.py` — preserve the explicit float32 fixture contract;
  the dtype must remain explicit so JAX x64 settings cannot change the
  deterministic training trajectory.
- `tests/test_serialization.py` — owns a second direct `save_file` test helper,
  dtype parameter annotations, and dtype constructor references.
- `tests/test_training.py` and `tests/test_notebooks.py` — contain additional
  explicit `Any` uses discovered by repository-wide inventory; include only if
  the editor confirms the same diagnostic applies project-wide.
- `README.md`, `pyproject.toml`, lockfiles, and dependency installation — out
  of scope. README polish is already committed as `5dcb544`.

### Approaches

1. **Local source-truth annotations and intentional casts** — Cast only the
   two invalid test values through `object`; replace test-only `Any` with
   `DTypeLike`, `object`, `NoReturn`, or a precise mapping; use a recursive
   parameter-tree type only where it matches the existing serialization
   contract.
   - Pros: preserves runtime behavior and public `ArrayLike` contracts; fixes
     root classes instead of adding one suppression per line.
   - Cons: generic optimizer/training pytrees and JSON parser results need
     careful typing; a recursive alias could expose unsupported custom-pytree
     assumptions.
   - Effort: Medium.

2. **Typed wrapper/Protocol for safetensors** — Define a private callable or
   Protocol for the exact `save_file` operation and, if needed, the
   `safe_open.get_tensor` handle; bind the third-party callable at the local
   boundary in production and in the independent test artifact helper.
   - Pros: isolates the dependency's partial/generated stubs, documents the
     exact contract MicroANNima uses, and avoids global unknown-type settings.
   - Cons: the local signature must be reviewed if safetensors changes its API.
   - Effort: Low.

3. **Explicit dtype aliases and boundaries** — Use typed NumPy dtype specs or
   explicit strings for float32 defaults/fixtures and annotate normalized dtype
   values before passing them to JAX random APIs. Preserve bfloat16 and x64
   behavior through focused runtime tests.
   - Pros: addresses the JAX dynamic re-export at the narrowest boundary and
     keeps dtype behavior intentional under different JAX configurations.
   - Cons: replacing constructor-style `jnp.float32(...)` requires care where
     a JAX scalar array, rather than only a dtype spec, is intended.
   - Effort: Low to Medium.

4. **Global BasedPyright configuration or suppression** — Disable invalid-cast,
   explicit-`Any`, unknown-type, or unknown-argument diagnostics in project or
   editor configuration.
   - Pros: immediate disappearance of the reported warnings.
   - Cons: hides real boundary mistakes, masks unrelated dependency issues,
     and violates the project's preference for narrow source truth. It also
     cannot be validated here because BasedPyright is unavailable.
   - Effort: Low, but rejected.

### Recommendation

Use approaches 1–3 together as one bounded typing cleanup. Start with the two
confirmed negative-test casts, then make the production/test dtype boundaries
explicit, and type the safetensors adapter at its two independent call sites.
Treat explicit `Any` as separate root classes: tighten test-only and
serialization-specific boundaries; do not silently redesign the public generic
`PyTree` contracts in optimizers/training. If BasedPyright confirms those two
aliases are in scope, make their replacement (or a single documented local
boundary decision) an explicit proposal risk rather than widening or narrowing
the runtime API by guesswork.

Recommended scope is expected to remain below the 400 changed-line review
budget, with no chained PR needed. The proposal should define acceptance by
cluster, retain the runtime rejection and deterministic float32 tests, and make
the final Zed/BasedPyright refresh a required diagnostic gate. It should not
claim BasedPyright cleanliness from the passing `uv run ty check` result.

#### Evidence strategy

- Preserve focused behavior coverage for the loss/metric rejection tests,
  `tests/test_learning.py`, and serialization round trips/atomic failure paths.
- After implementation, run the configured CPU pytest suite,
  `uv run ruff format --check .`, `uv run ruff check .`, `uv run ty check`, and
  `uv build`.
- Refresh BasedPyright in Zed and record the exact remaining diagnostics and
  locations. No BasedPyright installation is permitted for this change.
- If the editor still reports additional list casts or all 35 float32
  references, revise the proposal by root cluster before editing; do not add
  unrelated line suppressions.

### Risks

- A dtype-spec replacement must preserve float32 under `JAX_ENABLE_X64=1`,
  including the deterministic learning fixture and bfloat16 serialization
  cases.
- Tightening `ParameterTree` or generic `PyTree` annotations could reject valid
  JAX custom pytrees or create false positives even though runtime behavior is
  correct.
- A local safetensors Protocol can drift from the dependency; the current
  safetensors 0.8.0 source/stubs must remain the evidence baseline.
- The exact BasedPyright rule configuration and diagnostic line mapping cannot
  be proven without the editor, so final acceptance needs editor confirmation.

### Ready for Proposal

Yes, for a bounded proposal covering the confirmed casts, explicit dtype
boundaries, and typed safetensors adapter. The proposal must keep the
project-wide `Any` inventory and unconfirmed list/float32 candidates as an
editor-gated risk, explicitly exclude global suppression and public
`ArrayLike`/runtime contract changes, and stop for approval if a broader
production pytree redesign would be required.
