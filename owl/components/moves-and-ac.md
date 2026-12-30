# Moves and AC Anti-Unification

Soundness-guided macro-move neighborhood and AC-normalized lemma discovery (`moves.py`, `normal.py`).

## State
- Canonicalized term shapes modulo commutativity and associativity of `+` and `*`.

## Capabilities
- Enumerate proof moves: `automate_have` / `automate_decl` (`simp`, `omega`, `linarith`, `positivity`, `nlinarith`, `rfl`), `extract_have`, `inline_decl`, `dedup`, `delete_have`, `delete_decl`, and `unalias`.
- **Generalize modulo AC (`generalize`):** Anti-unify repeated `have` statements differing in variable choice or commutative/associative term ordering (including `intro`'d variables and shared hypotheses) into a single reusable lemma bridged via `simpa` or `linarith`.

## Interfaces
- **exposes:** `enumerate_moves`, `Move`, `normal.shape`. (There is no `normalize_ac` function.)
- **depends on:** [proof-ast](proof-ast.md).

## Invariants
- Automation sidegrades on already-automated single-tactic proofs are suppressed to avoid neutral random-walk churn.
