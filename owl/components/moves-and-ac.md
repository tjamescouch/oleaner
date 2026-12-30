# Moves and AC Anti-Unification

Soundness-guided macro-move neighborhood and AC-normalized lemma discovery (`moves.py`, `normal.py`).

## State
- Canonicalized term shapes modulo commutativity and associativity of `+` and `*`.

## Capabilities
- Enumerate reversible and simplifying proof moves: `automate` (`simp`, `omega`, `linarith`, `positivity`, `nlinarith`, `rfl`), `extract_have`, `inline_decl`, `merge_decls`, `delete_decl`, and `drop_alias`.
- **Generalize modulo AC (`generalize`):** Anti-unify repeated `have` statements differing in variable choice or commutative/associative term ordering (including `intro`'d variables and shared hypotheses) into a single reusable lemma bridged via `simpa` or `linarith`.

## Interfaces
- **exposes:** `enumerate_moves`, `normalize_ac`, `Move`.
- **depends on:** [proof-ast](proof-ast.md).

## Invariants
- Automation sidegrades on already-automated single-tactic proofs are suppressed to avoid neutral random-walk churn.
