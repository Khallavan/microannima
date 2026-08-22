# Development Type Compatibility Specification

## Purpose

Define development-time typing boundaries that resolve confirmed BasedPyright
diagnostic clusters while preserving MicroANNima's runtime behavior, public
contracts, portable serialization, and generic JAX transformation support.

## Requirements

### Requirement: Intentional negative tests may cross runtime boundaries

Negative tests MUST be able to submit intentionally invalid values to runtime
validation without a direct statically invalid cast. Production numerical
signatures MUST remain narrow and MUST continue to reject those values at
runtime.

#### Scenario: String input remains a tested runtime rejection

- GIVEN a loss or metric negative test uses a string sequence outside `ArrayLike`
- WHEN the test invokes the public numerical boundary through an intentional typed crossing
- THEN the runtime rejection remains observable and no invalid direct-cast diagnostic is introduced

### Requirement: JAX dtype arguments remain explicit and known

JAX random APIs MUST receive a known typed dtype rather than unknown `Any`.
Explicit float32 behavior MUST be preserved when JAX x64 is enabled, including
deterministic learning fixtures and supported dtype-specific tests.

#### Scenario: x64 does not change explicit float32 behavior

- GIVEN JAX x64 is enabled and the default initializer or learning fixture runs
- WHEN parameters or the deterministic fixture are produced
- THEN the established float32 dtype and results remain unchanged and the random call has no unknown-`Any` dtype argument

### Requirement: Safetensors typing is isolated at the consumed boundary

Partially typed safetensors operations MUST be represented by a precise local
contract containing only the calls and values consumed by this project. The
change MUST NOT alter serialized format, weights-only semantics, round-trip
values, or atomic failure behavior.

#### Scenario: Valid serialization remains compatible

- GIVEN a supported parameter tree is saved and loaded
- WHEN the serialization round trip completes
- THEN the existing artifact format, values, and weights-only contents remain compatible

#### Scenario: Failed writes remain atomic

- GIVEN serialization encounters a write or validation failure
- WHEN the save operation aborts
- THEN an existing destination is preserved and no partially committed artifact is exposed

### Requirement: Confirmed explicit Any sites are tightened locally

Confirmed test-only and serialization-specific explicit `Any` sites MUST have
precise local types. Generic optimizer and training pytree boundaries MUST stay
open enough to preserve valid JAX pytrees, including custom pytree structures.

#### Scenario: Generic pytree behavior is preserved

- GIVEN an optimizer or training operation receives a valid custom JAX pytree
- WHEN the operation executes and is transformed as previously supported
- THEN it remains accepted without requiring a narrower public pytree contract

### Requirement: Diagnostic scope remains bounded

The change MUST NOT add global diagnostic suppression, widen public `ArrayLike`
contracts, or perform speculative mass rewrites of unconfirmed diagnostics.
Work requiring broader pytree redesign or exceeding the 400-line review budget
MUST stop for explicit approval.

#### Scenario: Unconfirmed diagnostics remain editor-gated

- GIVEN Zed reports additional casts, dtype references, or `Any` sites outside the confirmed clusters
- WHEN remediation scope is evaluated
- THEN those sites remain unchanged until editor evidence and approval authorize expansion

### Requirement: Automated and editor evidence are distinguished

Acceptance MUST include the full configured CPU pytest suite, Ruff format check,
Ruff lint, `ty check`, and `uv build`. A Zed/BasedPyright refresh MUST record
exact remaining diagnostics separately; passing `ty check` MUST NOT be claimed
as proof of BasedPyright cleanliness, and BasedPyright MUST NOT be installed for
this change.

#### Scenario: Verification reports both evidence classes

- GIVEN all configured runtime and quality commands complete
- WHEN the change is assessed after a Zed/BasedPyright refresh
- THEN automated results prove repository behavior and quality while editor results separately prove or gate diagnostic resolution
