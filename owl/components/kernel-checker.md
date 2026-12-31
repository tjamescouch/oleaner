# Kernel Checker

Verification oracle gating every proposed proof state against the Lean 4 kernel (`checker.py`).

## State
- Content-addressed verification result cache and optional persistent Lean `repl` subprocess handle.

## Capabilities
- Check candidate `.lean` buffers via standalone `lean` / `lake env lean` (`FileChecker`), a persistent `leanprover-community/repl` process started with `lake env` (`ReplChecker`), or deterministic test oracles (`MockChecker`).
- Cache `(toolchain+source_sha256 -> ok/errors)` outcomes so revisited states avoid redundant elaboration.

## Interfaces
- **exposes:** `FileChecker`, `ReplChecker`, `MockChecker`.
- **depends on:** Local `elan` / `lake` Lean 4 toolchain at runtime.

## Invariants
- Any nonzero exit code, `: error` diagnostic, or `'sorry'` warning evaluates to `False`.
