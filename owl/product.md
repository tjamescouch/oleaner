# oleaner

Simulated annealing over kernel-checked **Lean 4** proofs. The goal is to reduce verbose or machine-generated proofs toward a shorter, more structured form. These files are design notes. Some parts describe plans, and each component file says which.

Once a Lean 4 proof type-checks, `oleaner` searches the space of valid proofs via structured macro-moves (collapsing routine steps into standard tactics such as `simp`, `omega`, `linarith`, `positivity`, `nlinarith`; extracting reused subproofs; finding shared lemmas via anti-unification modulo commutativity and associativity (AC)) while requiring at every step that the Lean 4 kernel accepts the entire file with zero `sorry` or escape hatches.

There is an optional path that uses [`ocompute`](https://github.com/tjamescouch/ocompute) for a candidate prefilter, runs parallel-tempering replicas, and wraps the result in a `Witness` record. It has been run on one machine on small files. It has not been run on a large Mathlib development, and neural proposal scoring is not implemented.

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
