# Parallel Tempering Dispatch

Status: design. `annealer/cluster_dispatch.py` implements replicas, the prefilter, replica exchange and the final re-check on one machine. `FabricRouter` probing, thermal headroom, Colab capacity, neural rewrites and a lock-free cache are not in the code. Workers run `lean` or `lake env lean` per check, not persistent `ReplChecker` processes.

1. Given an input `.lean` proof and an `ocompute` `DispatchPolicy`, `FabricRouter` probes online CPU core pools (for `lake env repl`), thermal headroom, and optional GPU/Colab proposal capacity.
2. `oleaner` initializes $K$ temperature replicas ($T_1 < \dots < T_K$, plus a $T=0$ greedy polish lane) sharing a lock-free content-addressed kernel verification cache.
3. Within each epoch:
   - Vectorized pre-screening scores candidate macro-moves by $\Delta E$ and AC-fingerprint novelty, pruning tabu and dominated sidegrades.
   - Surviving candidates and optional GPU-batched neural rewrites are farmed in parallel across persistent `ReplChecker` workers on the highest-throughput CPU backend (`mac-studio` M3 Ultra by default).
   - Adjacent replicas periodically attempt Metropolis replica-exchange swaps $\min(1, \exp((E_i - E_j)(1/T_i - 1/T_j)))$, allowing low-temperature chains to inherit structural generalizations discovered at higher temperatures.
4. The globally minimal-energy state is re-checked once by the local trusted Lean 4 kernel and returned inside an `ocompute` `Witness` recording energy drop $E_0 	o E^\star$ and full hardware provenance.
