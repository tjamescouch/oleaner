# oleaner

Simulated annealing over kernel-checked **Lean 4** proofs to distil verbose or machine-generated proofs down to their irreducible conceptual skeleton.

Once a Lean 4 proof type-checks, `oleaner` searches the space of valid proofs via structured macro-moves—collapsing routine steps into standard tactics (`simp`, `omega`, `linarith`, `positivity`, `nlinarith`), extracting reused subproofs, and discovering hidden shared lemmas via anti-unification modulo commutativity and associativity (AC)—while enforcing at every step that the Lean 4 kernel accepts the entire file with zero `sorry` or escape hatches.

For large Mathlib developments, `oleaner` integrates declaratively with [`ocompute`](https://github.com/tjamescouch/ocompute) to farm parallel-tempering replicas, speculative tactic batches, and neural proposal scoring across the most efficient available hardware backends while wrapping kernel-checked reductions in a `Witness` certificate.

## Components
- [proof-ast](components/proof-ast.md)
- [moves-and-ac](components/moves-and-ac.md)
- [annealer-loop](components/annealer-loop.md)
- [kernel-checker](components/kernel-checker.md)
- [explode-and-reheat](components/explode-and-reheat.md)
- [ocompute-dispatch](components/ocompute-dispatch.md)

## Behaviors
- [proof-annealing](behaviors/proof-annealing.md)
- [parallel-tempering-dispatch](behaviors/parallel-tempering-dispatch.md)

## Constraints
- [constraints](constraints.md)
