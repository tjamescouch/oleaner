# Constraints

## Soundness & Kernel Invariants
- **Theorem statement invariance:** Target theorem signatures, binders, types, and non-theorem lines (`import`, `def`, `namespace`, comments) must remain byte-identical across every accepted move.
- **Zero escape hatches:** Candidate states introducing `sorry`, `admit`, `axiom`, `native_decide`, `set_option`, `decreasing_by`, `implemented_by`, `extern`, or `unsafe` (or emitting `declaration uses 'sorry'`) must be unconditionally rejected before acceptance.
- **Always-valid trajectory:** Every accepted state in the Markov chain must pass full Lean 4 kernel verification.

## Dependencies
- Core proof parser, AC normalizer, move generator, and Metropolis-Hastings engine use only the Python 3.11+ standard library. Optional LLM proposal moves (`anthropic`) remain strictly opt-in.
