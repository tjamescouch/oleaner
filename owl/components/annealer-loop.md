# Annealer Loop

Description-length energy model and Metropolis-Hastings search with layer freezing, restarts, and zero-temperature polish (`energy.py`, `anneal.py`).

## State
- Current checked `LeanFile`, best-seen `LeanFile`, temperature schedule, tabu move ring, and frozen-declaration set.

## Capabilities
- Score proofs by description-length energy (token count, nesting depth, tactic complexity, and declaration overhead).
- Accept uphill Metropolis detours to escape local minima, freeze converged helper lemmas whose full neighborhood yields no gain, jump back to best-found states on exhaustion, and finish with greedy zero-temperature descent (`polish`).

## Interfaces
- **exposes:** `anneal`, `compute_energy`, `AnnealConfig`.
- **depends on:** [moves-and-ac](moves-and-ac.md) and [kernel-checker](kernel-checker.md).

## Invariants
- Reported best proof is always the lowest-energy kernel-verified state visited across the entire run.
