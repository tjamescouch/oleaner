# Proof AST

Round-trip structural parser and renderer for tactic-mode Lean 4 files (`syntax.py`, `proof.py`).

## State
- `LeanFile` decomposed into verbatim non-proof spans and structured `Decl` / nested `Have` trees with bracket-aware binder and token metadata.

## Capabilities
- Parse `.lean` source files losslessly so unmodified declarations round-trip identically.
- Re-indent nested `have` blocks and top-level helper lemmas deterministically after structural edits.

## Interfaces
- **exposes:** `LeanFile.parse`, `LeanFile.render`, `LeanFile`, `Decl`, `Have`. (There are no `parse_lean_file` or `render_lean_file` functions.)
- **depends on:** Python standard library only.

## Invariants
- Parsing followed by rendering with zero moves preserves theorem headers and non-proof spans byte-for-byte.
