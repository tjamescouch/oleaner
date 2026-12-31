# Stage-1 Full 249-File Sub-DAG Compaction Receipt (`Breakdown.Uniqueness.Space`)

- **Upstream Repository:** `tristanbuckmaster/navier-stokes` @ `ad53419de079eb8f95f60313473374624a348546`
- **Mac Studio Worktree:** `/Users/jamescouch/dev/buckmaster-stage1-uniqueness` (branch `stage1-uniqueness-compacted`)
- **Column 1 Commit (Whole-SubDAG Dead-Theorem Baseline):** `90b73dc63bf791c4878a17af309b985486d51dc5`
- **Column 2 Commit (`oLeaner` Simultaneous Bitvector Intra-Proof Compaction):** `27ea046edd326e326d3c00cf7eb926552ce862cc`
- **Frozen Public ABI & Definitions:** `git diff ad53419de079 -- lean/Challenge.lean lean/Breakdown/Defs.lean` is **empty** (`0` bytes changed).
- **End-to-End Build & Axiom Receipt:**
  - `lake build Breakdown.Uniqueness.Space` -> **exit `0`** (`0` `sorry`)
  - `'Breakdown.breakdownOnSpace_of_profile' depends on axioms: [propext, Classical.choice, Quot.sound]`

## Separate Two-Column Accounting

| Metric | Col 0: Pristine (`ad53419`) | Col 1: Dead-Theorem Baseline (`90b73dc`) | Col 2: `oLeaner` Bitvector Intra-Proof (`27ea046`) | Pure Intra-Proof Delta (Col 1 -> Col 2) | Combined Sub-DAG Delta (Col 0 -> Col 2) |
|---|---:|---:|---:|---:|---:|
| **Files** | `249` | `249` | `249` | `135 / 248` modules (`365` moves) | `144` modules reduced |
| **Total Lines** | `39,084` | `38,049` | `37,605` | **`-444` lines (`-1.17%`)** | **`-1,479` lines (`-3.78%`)** |
| **Non-blank Lines** | `35,003` | `34,032` | `33,588` | **`-444` lines (`-1.30%`)** | **`-1,415` lines (`-4.04%`)** |
| **Tokens** | `513,536` | `498,742` | `494,073` | **`-4,669` tokens (`-0.94%`)** | **`-19,463` tokens (`-3.79%`)** |
| **Declarations** | `2,336` | `2,272` (`-64` dead) | `2,272` (`0` added/dropped) | `0` signatures changed | `-64` dead internal theorems |
| **Energy** | `503,302.5` | `487,592.0` | `482,172.0` | **`-5,420.0` (`-1.11%`)** | **`-21,130.5` (`-4.20%`)** |
| **Normalized LZMA Bytes** | `267,700` | `259,820` | `257,964` | **`-1,856` B (`-0.71%`)** | **`-9,736` B (`-3.64%`)** |

## Top Intra-Proof Reductions (Column 2 Only — Zero Declarations Dropped)
1. `Breakdown.Uniqueness.DifferenceEstimateAux`: **`-8` lines, `-208` tokens** (`4` moves in `8` Lean calls)
2. `Breakdown.Transfer.Glue`: **`-10` lines, `-166` tokens** (`8` moves in `8` Lean calls)
3. `Breakdown.Uniqueness.FundSolDecay`: **`-8` lines, `-133` tokens** (`5` moves in `8` Lean calls)
4. `Breakdown.FreqTr.NiceDense`: **`-10` lines, `-126` tokens** (`7` moves in `8` Lean calls)
5. `Breakdown.Uniqueness.RegToolkit`: **`-9` lines, `-107` tokens** (`8` moves in `8` Lean calls)
6. `Breakdown.Uniqueness.PressureMollify`: **`-6` lines, `-94` tokens** (`2` moves in `8` Lean calls)
7. `Breakdown.Uniqueness.RegIdentifyAuxCont`: **`-4` lines, `-93` tokens** (`3` moves in `8` Lean calls)
8. `Breakdown.Uniqueness.RegPersistAuxHeat`: **`-4` lines, `-87` tokens** (`3` moves in `8` Lean calls)
9. `Breakdown.FreqTr.H1Consistency`: **`-7` lines, `-85` tokens** (`7` moves in `8` Lean calls)
10. `Breakdown.Uniqueness.PressureReplace`: **`-7` lines, `-82` tokens** (`7` moves in `8` Lean calls)
11. `Breakdown.Uniqueness.FundSolMeanValue`: **`-10` lines, `-76` tokens** (`7` moves in `8` Lean calls)
12. `Breakdown.Uniqueness.RegAprioriAuxMildPart1`: **`-6` lines, `-76` tokens** (`5` moves in `8` Lean calls)
