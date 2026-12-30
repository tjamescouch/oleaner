# ocompute Dispatch

Status: partly implemented in `annealer/cluster_dispatch.py` (local worker pool, LAN-only host checks, `Witness` wrapping, oBorg client). GPU/Colab neural proposals, embedding retrieval, FPGA pre-filters, `via="colab"` and `ocompute.FabricRouter` routing are plans only. No run on more than one machine is recorded.

Planned heterogeneous execution adapter routing `oleaner`'s bottleneck stages across [`ocompute`](https://github.com/tjamescouch/ocompute) hardware backends and wrapping reduced proofs in a `Witness` monad.

## State
- Pool of persistent `lake env repl` worker descriptors across local and LAN CPU nodes, optional GPU/Colab neural proposal endpoints, and cross-node content-addressed `(proof_sha256 -> kernel_verdict)` memoization table.

## Capabilities
- **Workload-matched backend placement:**
  - *High-core LAN CPU pools (`mac-studio` / multi-core workstations):* Farm concurrent `ReplChecker` evaluations across speculative move neighborhoods and parallel-tempering replicas ($T_1 < T_2 < \dots < T_K$).
  - *GPU / opt-in Colab burst backends:* Batch neural whole-declaration rewrite proposals (`replace_decl`) and embedding-guided premise/lemma retrieval without stalling local CPU elaboration cores.
  - *Vector / SWAR / FPGA pre-filters:* Accelerate high-fanout AC-canonical multiset fingerprinting (`normalize_ac`) and description-length $\Delta E$ pre-screening over large Mathlib files before invoking the Lean kernel.
- **Monadic `Witness` packaging:** Return `Witness[LeanFile]` pairing the minimal-energy proof with provenance (replica path, backend nodes, kernel checks cached vs. elaborated, wall time) and formal `TrustEvidence` (`VERIFIED` iff Lean 4 kernel exit `0`, zero `sorry`, and byte-identical theorem statements).

## Interfaces
- **exposes:** Planned `via` policy hooks (`via="auto" | "mac-studio" | "laptop" | "colab"`) and `Witness[LeanFile]` output adapter.
- **depends on:** [annealer-loop](annealer-loop.md), [kernel-checker](kernel-checker.md), [moves-and-ac](moves-and-ac.md), and optional `ocompute.FabricRouter`.

## Invariants
- No accelerator pre-filter or neural proposal ever bypasses `KernelChecker`; untrusted remote/cloud workers return candidate `.lean` text that is re-verified locally by the trusted Lean 4 kernel before `Witness` promotion to `VERIFIED`.
