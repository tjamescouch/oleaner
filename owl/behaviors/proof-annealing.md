# Proof Annealing

1. Parse input `.lean` file into `LeanFile` and verify the starting proof passes both syntactic invariants and the Lean 4 kernel.
2. At each temperature step, enumerate candidate macro-moves (and optional `--llm` whole-declaration proposals) on unfrozen declarations, skipping cached/tabu rejects.
3. Verify the candidate against invariant checks (statement preservation, zero banned keywords) and the Lean 4 kernel.
4. Accept or reject via the Metropolis criterion on description-length energy $\Delta E / T$, freezing declarations whose neighborhood is exhausted and restarting from the best state when stuck.
5. Run zero-temperature greedy polish on the best state, emit the annealed `.lean` proof alongside its `.jsonl` trajectory log, and report final energy reduction.
