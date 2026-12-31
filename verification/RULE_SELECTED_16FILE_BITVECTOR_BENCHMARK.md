# Rule-Selected 16-File `NEXT_TEST_PROTOCOL` Benchmark (`protect_public = true`)

- **Upstream commit:** `tristanbuckmaster/navier-stokes` @ `ad53419de079eb8f95f60313473374624a348546` (read directly via `git show <commit>:lean/<path>`)
- **Rule selection:** 4 prior files + all remaining `.lean` files in `lean/` importing only `Mathlib` with `<= 400` lines (`16` total in repository; `2` problem-statement files containing `sorry` dropped per protocol rule -> **`15` kept files**).
- **Public ABI protection:** `protect_public = true` (`0` public declarations added, removed, or retyped on every file; deterministic multi-theorem bitvector engine produces identical output across seeds).
- **Pre-registered quarter threshold (`>= 25%` of `15` kept files = `>= 3.8` wins with `>= 1.0%` drop strictly beyond Deletion Baseline `B`):**
  - **`tokens` energy:** **`7 / 15` wins (`46.7%`)** -> **`YES`**
  - **`compressed` (`lzma`) energy:** **`3 / 15` wins (`20.0%`)** -> **`NOT SHOWN`**

## Per-File Results (All Kept & Dropped Inputs Reported)

| File | Lines (A -> B -> C) | `tokens` Energy (A -> B -> C) | `C vs B` (`tokens`) | `compressed` LZMA Bytes (A -> B -> C) | `C vs B` (`lzma`) | Moves | Checks |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Breakdown/Cert/SupBoundReal.lean` | 115 -> 115 -> 112 | 1424.5 -> 1424.5 -> 1391.5 | -2.32% **WIN** | 1156 -> 1156 -> 1144 | -1.04% **WIN** | 3 | 10 |
| `Breakdown/CertCell/PatchRoughTest.lean` | 348 -> 348 -> 343 | 5878.5 -> 5878.5 -> 5840.5 | -0.65% | 4908 -> 4908 -> 4880 | -0.57% | 4 | 10 |
| `Breakdown/Uniqueness/RegAprioriAuxIntegralIneq.lean` | 264 -> 264 -> 260 | 4274.0 -> 4274.0 -> 4231.0 | -1.01% **WIN** | 3276 -> 3276 -> 3256 | -0.61% | 3 | 10 |
| `Breakdown/Uniqueness/RegAprioriAuxMildPart2.lean` | 142 -> 142 -> 142 | 2139.5 -> 2139.5 -> 2139.5 | -0.00% | 1996 -> 1996 -> 1996 | -0.00% | 0 | 9 |
| `Breakdown/Cert/CompactPerturbation.lean` | 62 -> 62 -> 59 | 734.0 -> 734.0 -> 696.0 | -5.18% **WIN** | 932 -> 932 -> 920 | -1.29% **WIN** | 2 | 10 |
| `Breakdown/Cert/FixedPointCount.lean` | 142 -> 142 -> 141 | 1321.0 -> 1321.0 -> 1311.0 | -0.76% | 1512 -> 1512 -> 1508 | -0.26% | 1 | 10 |
| `Breakdown/Defs.lean` | 101 -> 101 -> 101 | 0.0 -> 0.0 -> 0.0 | -0.00% | 0 -> 0 -> 0 | -0.00% | 0 | 1 |
| `Breakdown/Held/Statements.lean` | 37 -> 37 -> 37 | 0.0 -> 0.0 -> 0.0 | -0.00% | 0 -> 0 -> 0 | -0.00% | 0 | 1 |
| `Breakdown/Spectral/Complexify.lean` | 230 -> 230 -> 229 | 977.0 -> 977.0 -> 965.0 | -1.23% **WIN** | 1112 -> 1112 -> 1104 | -0.72% | 1 | 10 |
| `Breakdown/Spectral/ProjectionAlgebra.lean` | 97 -> 97 -> 94 | 1669.5 -> 1669.5 -> 1636.5 | -1.98% **WIN** | 1376 -> 1376 -> 1364 | -0.87% | 3 | 10 |
| `Breakdown/Spectral/Resolvent.lean` | 151 -> 151 -> 149 | 1771.0 -> 1771.0 -> 1743.0 | -1.58% **WIN** | 1872 -> 1872 -> 1860 | -0.64% | 2 | 10 |
| `Breakdown/Spectral/Separation.lean` | 104 -> 104 -> 103 | 1670.5 -> 1670.5 -> 1655.5 | -0.90% | 1844 -> 1844 -> 1832 | -0.65% | 1 | 10 |
| `Breakdown/Spectral/SpectrumEigen.lean` | 75 -> 75 -> 69 | 820.0 -> 820.0 -> 790.0 | -3.66% **WIN** | 1116 -> 1116 -> 1096 | -1.79% **WIN** | 1 | 10 |
| `Challenge.lean` | 110 -> 110 -> 110 | 33.0 -> 33.0 -> 33.0 | -0.00% | 180 -> 180 -> 180 | -0.00% | 0 | 1 |
| `FractionalChallenge.lean` | 82 -> 82 -> 82 | 68.0 -> 68.0 -> 68.0 | -0.00% | 208 -> 208 -> 208 | -0.00% | 0 | 1 |

## Dropped Inputs (Recorded Per Protocol Rule)

- `Breakdown/Cert/WeakCompact.lean`: dropped — input check failed ({27}).
