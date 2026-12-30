# Annealer Loop

Description-length energy model and Metropolis-Hastings search with layer freezing, restarts, and zero-temperature polish (`energy.py`, `anneal.py`).

## State
- Current checked `LeanFile`, best-seen `LeanFile`, temperature schedule, tabu move ring, and frozen-declaration set.

## Capabilities
- Score proofs by a description-length style energy (token count, `have` nesting depth, per-tactic automation surcharges, and an optional per-declaration overhead).
- Accept uphill Metropolis detours to escape local minima, freeze converged helper lemmas whose full neighborhood yields no gain, jump back to best-found states on exhaustion, and finish with greedy zero-temperature descent (`polish`).

## Interfaces
- **exposes:** `Annealer`, `check_invariants`, `energy`, `Config`. (Earlier text listed `anneal`, `compute_energy` and `AnnealConfig`. Those names are not in the code.)
- **depends on:** [moves-and-ac](moves-and-ac.md) and [kernel-checker](kernel-checker.md).

## Invariants
- The returned proof is the lowest-energy state the run visited, and every visited state passed the checker.
