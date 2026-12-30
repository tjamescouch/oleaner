# Constraints

## Soundness & Kernel Invariants
- **Theorem statement invariance:** Target theorem signatures, binders, types, and non-theorem lines (`import`, `def`, `namespace`, comments) must remain byte-identical across every accepted move.
- **Zero escape hatches:** Candidate states introducing `sorry`, `admit`, `axiom`, `native_decide`, `set_option`, `decreasing_by`, `implemented_by`, `extern`, or `unsafe` (or emitting `declaration uses 'sorry'`) must be unconditionally rejected before acceptance.
- **Always-valid trajectory:** Every accepted state in the Markov chain must pass full Lean 4 kernel verification.

## Heterogeneous Backend Honesty (`ocompute` Alignment)
These are design rules. Colab, cloud and FPGA backends are not implemented, and no multi-machine run is recorded.
- **Right workload on the right silicon:** Dependent-type elaboration (`lean` / `lake env repl`) is pointer-heavy sequential tree unification and must route to high-core-count, large-RAM CPU nodes (e.g., 32-core Mac Studio M3 Ultra persistent REPL pools) rather than pretending the Lean kernel itself runs inside GPU/FPGA SIMD lanes.
- **Accelerator offloads where math actually vectorizes:** GPU/Colab and vectorized/FPGA backends are reserved for workloads with genuine data parallelism: batched LLM whole-declaration move generation, polynomial/multiset AC-hash pre-screening across large lemma libraries, and parallel replica orchestration.
- **Opt-in off-LAN bursting & thermal limits:** Dispatches through `ocompute` stay LAN-local by default under node thermal/load caps, bursting to external Colab/cloud compute only under explicit `via` policy and compute-unit budgets.

## Dependencies
- Core proof parser, AC normalizer, move generator, and Metropolis-Hastings engine use only the Python 3.11+ standard library. Optional `ocompute` fabric routing and LLM proposal moves (`anthropic` / local models) remain strictly opt-in.
