# Explode and Reheat (Geodesic / Steiner-DAG Relaxation)

Proof-melting operator (`explode.py`) and basin-hopping reheat cycle (`reheat_cycles`) that dissolve locked lemma boundaries and compound tactics so annealing contracts proofs onto discrete geodesics and Steiner minimal DAGs.

## State
- Melted single-target `LeanFile` DAG and monotonic global best-seen state `(best, best_E)` across reheat epochs.

## Capabilities
- **Geodesic & Steiner-DAG Relaxation:**
  - Linear equational/tactic chains (`rw`, `calc`) correspond to paths on the weighted deduction graph whose description-length energy $E$ is arc length; `explode` exposes intermediate vertices so backtracks and detours contract onto a **discrete geodesic** $d(\Gamma, P)$.
  - Branching proofs with reused lemmas (`extract_have`, AC `generalize`) form directed acyclic hypergraphs; melting artificial lemma walls allows redundant parallel strands to fuse into a **Steiner minimal DAG** (discrete curve-shortening / minimal-surface relaxation under Lean 4's `Prop` proof irrelevance).
- **Three-stage proof melting (`explode`):**
  1. Inline used helper declarations into `target` and prune dead helpers.
  2. Shatter multi-rule `rw [r1, r2, ...]` tactics into atomic kernel-checked rewrite steps.
  3. Hoist non-capturing nested `have` blocks into the enclosing scope so AC anti-unification (`generalize`) can discover cross-lemma shared subproofs.
- **Self-supervised Mathlib round-trip oracle:** Any kernel-valid theorem at energy $E_0$ can be exploded to $E_{\text{hot}} > E_0$ and re-annealed to verify $E_{\text{final}} \le E_0$ (or discover $E_{\text{final}} < E_0$).

## Interfaces
- **exposes:** `explode(file, target, checker)`, `oleaner explode` CLI subcommand, and `Config.reheat_cycles` / `--reheat`.
- **depends on:** [proof-ast](proof-ast.md), [moves-and-ac](moves-and-ac.md), and [kernel-checker](kernel-checker.md).

## Invariants
- Every step of `explode` when run with a `Checker` preserves full Lean 4 kernel validity and target theorem signatures.
- Reheating never degrades the returned proof: `best_E` is tracked monotonically across all melt-and-contract cycles.
