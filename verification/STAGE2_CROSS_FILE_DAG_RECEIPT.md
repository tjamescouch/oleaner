# Stage-2 Cross-File Import-DAG Anti-Unification & Cycle-Free LCA Hoisting Receipt

Thoughtscape (`oLeaner`) Stage-2 multi-file import-DAG compaction audit and Lean 4 kernel verification receipt, generated reproducibly by `scripts/run_cross_file_dag_audit.py` (`verification/stage2_cross_file_dag_results.json`).

## 1. Mathematical & Selection-Calculus Formulation

```math
(H^*, \mathcal{C}^*) = \arg\max_{H \in V \cup \{S\}} \left( \sum_{i=1}^k |T_i| - \left(|T_{\mathrm{hoist}}(H)| + \sum_{i=1}^k |T_{\mathrm{call},i}(H)| + \Delta_{\mathrm{import}}(H)\right) \right)
\quad \text{s.t.}\quad \mathrm{acyclic}(G'(H)),\ \forall d \in D(T): \mathrm{def}(d) \preceq_{G'(H)} H,\ \forall C_i: H \preceq_{G'(H)} C_i,\ \mathrm{Kern}(G'(H)) = \mathrm{ok}
```
```sel
best_hoist = @ -(sum_i |T[i]| - (|T_hoist(?H)| + sum_i |T_call(i, ?H)| + delta_import(?H)))
             where acyclic(dag_with(?H)) == 1
               and deps_covered(D_T, ?H) == 1
               and consumers_reach(?H, C) == 1
               and kernel_and_axioms_ok(rewrite(?H)) == 1
```

## 2. Universal Dual-Oracle Differential DAG Verification

Every repository import graph $G = (V, E)$ and every candidate cross-file placement $G'(H)$ is verified side-by-side by two independent implementations in `annealer/cross_file_dag.py`:

1. **`ImportDAG` (`oLeaner` Bitset Engine):** Comment-aware `import` header parser + Kahn topological ordering + $O(1)$ arbitrary-width integer bitset transitive reachability (`anc_mask`, `desc_mask`), exact bitwise DAG Lowest-Common-Ancestor (`lowest_common_ancestors`), and package-layering guard (`respects_module_layering`).
2. **`ReferenceImportDAGOracle` (Independent Graph-Theoretic Reference Oracle):** Zero shared state with `ImportDAG`; runs an independent character-level comment scrubber, 3-color DFS cycle check, per-vertex BFS all-pairs transitive closure across all $|V|^2$ pairs, and brute-force set-intersection LCA and post-placement verification (`verify_placement`).

Across all **`4,930` modules** in the two Navier-Stokes / Euler Lean 4 repositories below, `ImportDAG` and `ReferenceImportDAGOracle` agreed **100.00%** across all **`12,227,722`** ordered reachability pairs (`0` cycle or closure discrepancies).

---

## 3. Real Navier-Stokes & Euler Corpus Cross-File DAG Audit (`protect_public = True`)

Settings: `protect_public = True`, `respect_layering = True`, `min_tokens = 12` (and `Challenge*` + `Breakdown.Defs` frozen on `tristanbuckmaster/navier-stokes`). Note: audit figures below are static cycle-free token-delta estimates; actual Lean 4 kernel acceptance on a multi-file sub-DAG is recorded separately in Section 4.

| Corpus | Modules (`\|V\|`) | Internal Import Edges (`\|E\|`) | Max DAG Depth | Roots / Leaves | Dual-Oracle Pairs Verified | Cross-File Iso Proof-Body Clusters (`>=3` lines) | Cross-File Decl / `have` Clone Clusters | Cycle-Free Hoistable Clusters | Existing Zero-Edge LCA (`0` new imports) | Cycle-Free Edge-Augmented Existing Host | Synthesized `SharedLemmas` Module | Total Est. Net Token Savings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tristanbuckmaster/navier-stokes` (`ad53419de079`) | `2,271` | `6,570` | `55` | `17 / 7` | `5,157,441` | `949` | `1,236` decl / `1,513` `have` | **`1,841`** | `1,100` (`-81,395` tok) | `714` (`-53,708` tok) | `27` (`-1,159` tok) | **`-136,262` tok** |
| `Breakdown.Uniqueness.Space` Sub-DAG (`ad53419de079`) | `249` | `458` | `20` | `8 / 1` | `62,001` | `32` | `62` decl / `34` `have` | **`62`** | `20` (`-758` tok) | `42` (`-1,671` tok) | `0` (`0` tok) | **`-2,429` tok** |
| `openai/NavierStokesAndEuler` (`f9e8bc5b38b6`) | `2,659` | `6,105` | `96` | `75 / 38` | `7,070,281` | `426` | `413` decl / `343` `have` | **`222`** | `169` (`-5,092` tok) | `52` (`-3,902` tok) | `1` (`-9` tok) | **`-9,003` tok** |

### Top Cycle-Free LCA Hoist Candidates in `tristanbuckmaster/navier-stokes` (`ad53419de079`)

1. `normPow_conv_le_of_dom` (`6` modules -> zero-edge LCA `Breakdown.FreqTr.GradSixDecay`): **`-4,172` tokens**
2. `cross_tail_le` (`5` modules -> zero-edge LCA `Breakdown.FreqTr.GradSixDecay`): **`-3,153` tokens**
3. `normPow_convolution_le` (`5` modules -> zero-edge LCA `Breakdown.Base.Realization`): **`-2,954` tokens**
4. `mollify_fderiv_apply` (`7` modules -> zero-edge LCA `Breakdown.FracCert.Defs`): **`-2,709` tokens**
5. `integrable_of_near_far` (`6` modules -> existing host `Breakdown.Frac.TorusSymmetry`): **`-2,526` tokens**
6. `tail_tendsto` (`6` modules -> zero-edge LCA `Breakdown.FreqTr.GradSixDecay`): **`-2,292` tokens**

---

## 4. End-to-End Multi-File Lean 4.33.1 + Mathlib4 Kernel & `#print axioms` Receipt

Executed via `LeanMultiFileVerifier` (`leanprover/lean4:v4.33.1`, Mathlib `0df444a360eaa60ab8c11dca51a86af692955474`, `-DautoImplicit=false -DmaxSynthPendingDepth=3`, `nice -n 15`, `OMP_NUM_THREADS=2`, `protect_public = True`) in an isolated overlay staging directory over an 8-module `Breakdown.Uniqueness` sub-DAG slice (`RegToolkit` frozen, `RegLocalAuxSymm`, `RegLocalAuxCurvePart1`, `RegLocalAuxCurvePart4`, `RegLocalAuxCurvePart5`, `RegEmbedAux`, `RegEmbed`, `RegIdentifyAuxDivFree`):

- **Transactions Committed / Rejected:** **`4` committed, `0` rejected**
- **Net Multi-File Delta:** **`-300` tokens · `-24` lines · `-302.0` energy · `-216` B per-file normalized LZMA · `-16` B joint multi-file LZMA**
- **Public Signature & Axiom Invariance:** `0` public declarations removed or retyped; all **`15 / 15`** public theorems across the touched modules compiled to `.olean` with exit code `0`, `0` `sorry`, and exact `#print axioms` invariance (`[Classical.choice, Quot.sound, propext]` before and after):

| Committed Cluster | Placement Mode | Target Host Module | Hoisted / Canonical Declaration | Net Tokens | Net Lines | Per-File LZMA | Joint LZMA |
|---|---|---|---|---:|---:|---:|---:|
| `decl:e2499a26be15ae61` | Cycle-free edge-augmented (`0` cycles in full 2,271-file DAG) | `Breakdown.Uniqueness.RegIdentifyAuxDivFree` | `Breakdown.SmoothFlow.Internal.RegIdentifyDivFree.aestronglyMeasurable_longitudinal` | **`-111`** | **`-10`** | `-64` B | `-4` B |
| `decl:586a3c413c57b06f` | Zero-edge Import-DAG LCA (`0` new imports) | `Breakdown.Uniqueness.RegLocalAuxSymm` | `Breakdown.SmoothFlow.rpow_two_eq` | **`-99`** | **`-6`** | `-64` B | `-12` B |
| `decl:2c4f03404de38bf8` | Shared import edge (`0` extra imports) | `Breakdown.Uniqueness.RegIdentifyAuxDivFree` | `Breakdown.SmoothFlow.Internal.RegIdentifyDivFree.inner_freqVec_eq` | **`-62`** | **`-5`** | `-68` B | `+8` B |
| `decl:cdee9f2e55c60957` | Shared import edge (`0` extra imports) | `Breakdown.Uniqueness.RegIdentifyAuxDivFree` | `Breakdown.SmoothFlow.Internal.RegIdentifyDivFree.norm_freqVec_eq` | **`-28`** | **`-3`** | `-20` B | `-8` B |
| **Total Verified Slice** | **Dual-Oracle + Lean 4.33.1 `.olean` + `#print axioms`** | **`5` touched modules** | **`15 / 15` public theorems axiom-invariant** | **`-300`** | **`-24`** | **`-216` B** | **`-16` B** |

## 5. Reproduction

```bash
nice -n 15 env OMP_NUM_THREADS=2 python3 scripts/run_cross_file_dag_audit.py
nice -n 15 env OMP_NUM_THREADS=2 pytest -q
```
