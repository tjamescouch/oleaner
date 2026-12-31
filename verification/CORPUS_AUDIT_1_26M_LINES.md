# Size and structure survey of two public Lean 4 repositories

> **Status of this file (2026-12-30).** The repository has no script or log that produced the numbers below.
> - **Rerun and confirmed:** the file counts (2,271 and 2,659) and the parse-then-render round trip on all 4,930 files, using local checkouts and a short loop over `LeanFile.parse`. The rerun counted 30,060 and 38,532 parsed declarations. The local checkout of the first repository had four locally modified files.
> - **Not rerun:** every table below (energy, `have` counts, depth, glue ratio), the timing figures, and the counts of affected theorems in section 3.
> - "Energy" is this tool's own score. A high score means a file is long by that score. It is not a finding that the file is badly written or that the annealer can shorten it. Only `SupBoundReal.lean`, `ProjectionAlgebra.lean` and `RegAprioriAuxMildPart2.lean` have been run through the annealer.

Full repository scan across **1,257,392 lines** (`4,930` `.lean` modules, `68,589` top-level `theorem`/`lemma` declarations, `83,796` typed `have` sub-claims) on `mac-studio`:

1. **`tristanbuckmaster/navier-stokes`** (`/Users/jamescouch/dev/navier-stokes-buckmaster/lean`)
   - **Toolchain:** `leanprover/lean4:v4.33.1` + Mathlib `0df444a360eaa60ab8c11dca51a86af692955474` (`lake exe cache get`: 8,690 prebuilt `.ltar` artifacts cached & decompressed).
   - **Scale:** `2,271` `.lean` files · `616,060` lines · `30,057` `theorem`/`lemma` declarations (`25,688` tactic-mode, `24` equation-compiler) · `59,908` typed `have`s + `34,137` untyped/destructuring `have`s.
   - **Standalone Mathlib-only root modules (zero internal project imports):** `17` modules (fast single-file checking: `4.35s–5.12s` via `lake env lean`, `0.72s` via `ReplChecker`).
   - **Hardened `oLeaner` round-trip (`LeanFile.parse(src).render() == src`):** `2,271 / 2,271` files (`100.00%`), `0` exceptions, `0` binder errors.

2. **`openai/NavierStokesAndEuler`** (`/Users/jamescouch/dev/navier-stokes-openai`)
   - **Toolchain:** `leanprover/lean4:v4.34.0-rc2` + Mathlib `v4.34.0-rc2` + Comparator `v4.34.0-rc2`.
   - **Scale:** `2,659` `.lean` files · `641,332` lines · `38,532` top-level `theorem`/`lemma` declarations (`28,823` tactic-mode) · `23,888` typed `have`s + `23,523` untyped/destructuring `have`s.
   - **Standalone Mathlib-only root modules (zero internal project imports):** `75` modules (fine-grained Mathlib imports, e.g. `Euler/EulerProof.lean`, `NavierStokes/AxisWeightEstimates.lean`, `NavierStokes/SimilarityCoordinates.lean`, `NavierStokes/ExponentLedger.lean`).
   - **Hardened `oLeaner` round-trip (`LeanFile.parse(src).render() == src`):** `2,659 / 2,659` files (`100.00%`), `0` exceptions, `0` binder errors.

---

## 1. Highest-energy modules: `tristanbuckmaster/navier-stokes` (`lean/`)

| Rank | Module | Lines | Decls | Typed `have`s | Untyped `have`s | Max `have` Depth | Glue Ratio (`<=4` lines) | Total Energy (`E`) | Nesting Energy (`E_nest`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `Breakdown/Cert/CoerciveSmoothPieceMuTransport.lean` | 2,422 | 85 | 349 | 184 | 3 | 17.6% | **45,059.0** | **1,624.0** |
| 2 | `Breakdown/Cert/ExtendedCoercivePieceMuTransport.lean` | 1,863 | 52 | 323 | 161 | 3 | 5.8% | **37,624.0** | **1,516.0** |
| 3 | `Breakdown/FracCell/GivenAuxPinSmoothLocalLeaves.lean` | 2,391 | 133 | 238 | 204 | 3 | 25.6% | **36,885.0** | **1,168.0** |
| 4 | `Breakdown/FracCell/LayoutRowValueVolume.lean` | 2,090 | 119 | 232 | 81 | 3 | **36.1%** | **36,593.5** | **1,116.0** |
| 5 | `Breakdown/FracCell/GivenProfilePowerFieldJumpsPieces.lean` | 2,448 | 111 | 214 | 254 | 2 | 20.7% | **35,115.5** | 936.0 |
| 6 | `Breakdown/FracCell/LayoutRowViscousSides.lean` | 1,949 | 73 | 270 | 125 | 3 | 24.7% | **34,539.0** | **1,272.0** |
| 7 | `Breakdown/FracCell/GivenAuxActuatorOpen.lean` | 2,036 | 95 | 167 | 237 | 3 | 22.1% | **31,657.0** | 856.0 |
| 8 | `Breakdown/FracCell/GivenAuxDualPartsRestOpenLeaves.lean` | 1,823 | 78 | 207 | 154 | 3 | 26.9% | **30,706.5** | 1,052.0 |
| 9 | `Breakdown/Cert/CoerciveSmoothBase.lean` | 1,631 | 75 | 232 | 63 | 2 | **36.0%** | **28,891.0** | 1,060.0 |
| 10 | `Breakdown/FracCell/ReductionAdjointFrameInverseSquareHalfPlane.lean` | 1,136 | 31 | 215 | 73 | 3 | 22.6% | **18,298.0** | **1,168.0** |

### Standalone root modules: `tristanbuckmaster/navier-stokes`

| Rank | Standalone Root Module | Lines | Public / Private Decls | Typed `have`s | Max Depth | Glue Ratio | Energy (`E`) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `Breakdown/FracCell/IntervalClosedBounds.lean` | 765 | 44 (`44` total) | 56 | 3 | 18.2% | **10,171.0** |
| 2 | `Breakdown/CertCell/PatchRoughTest.lean` | 348 | `18` pub / `0` priv | 52 | 2 | **38.9%** | **5,872.5** |
| 3 | `Breakdown/Uniqueness/RegAprioriAuxIntegralIneq.lean` | 264 | **`1` pub / `4` priv** | **56** | **4** | 20.0% | **4,272.5** |
| 4 | `Breakdown/Uniqueness/RegAprioriAuxMildPart2.lean` | 142 | **`1` pub / `2` priv** | **21** | 2 | **33.3%** | **2,132.0** |
| 5 | `Breakdown/Spectral/Resolvent.lean` | 151 | `14` pub / `1` priv | 7 | 1 | **40.0%** | **1,768.0** |
| 6 | `Breakdown/Spectral/ProjectionAlgebra.lean` | 97 | `2` pub / `3` priv | 13 | 2 | 20.0% | **1,669.5** |
| 7 | `Breakdown/Spectral/Separation.lean` | 104 | `2` pub / `1` priv | 18 | 2 | 0.0% | **1,667.5** |
| 8 | `Breakdown/Cert/SupBoundReal.lean` | 115 | `3` pub / `2` priv | 7 | 1 | 0.0% | **1,411.0** |

---

## 2. Highest-energy modules: `openai/NavierStokesAndEuler`

| Rank | Module | Lines | Decls | Typed `have`s | Untyped `have`s | Max `have` Depth | Glue Ratio (`<=4` lines) | Total Energy (`E`) | Nesting Energy (`E_nest`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `Euler/EulerProof.lean` *(standalone root!)* | 20,755 | 997 | 1,545 | 1,415 | 3 | 23.8% | **247,931.0** | **6,960.0** |
| 2 | `NavierStokes/CorrectionStep.lean` | 9,849 | 418 | 216 | 323 | 2 | 26.8% | **99,468.0** | **884.0** |
| 3 | `NavierStokes/CorrectionInitialization.lean` | 5,562 | 265 | 148 | 189 | 2 | 31.3% | **52,445.5** | 620.0 |
| 4 | `NavierStokes/CorrectionInitializationNoOptions.lean` | 5,573 | 265 | 148 | 189 | 2 | 31.3% | **52,445.5** | 620.0 |
| 5 | `NavierStokes/VariableGaugeMean.lean` | 3,004 | 156 | 189 | 148 | 2 | 30.1% | **39,008.5** | **772.0** |
| 6 | `NavierStokes/BaseResidual.lean` | 2,807 | 150 | 161 | 164 | 2 | 29.3% | **34,222.5** | 652.0 |
| 7 | `NavierStokes/ParticularWaveBounds.lean` | 2,602 | 93 | 127 | 103 | 2 | 29.0% | **33,343.0** | 540.0 |
| 8 | `NavierStokes/TransitionRamp.lean` | 2,253 | 137 | 101 | 80 | 2 | 24.8% | **27,150.5** | 440.0 |
| 9 | `NavierStokes/OutgoingEntranceCone.lean` | 2,180 | 167 | 162 | 186 | 2 | **38.9%** | **24,825.0** | 704.0 |
| 10 | `NavierStokes/PulseCone.lean` | 2,021 | 111 | 176 | 268 | 2 | 24.3% | **23,977.0** | **740.0** |

### Standalone root modules: `openai/NavierStokesAndEuler`

| Rank | Standalone Root Module | Lines | Decls | Typed `have`s | Max Depth | Glue Ratio | Energy (`E`) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `Euler/EulerProof.lean` | 20,755 | 997 | 1,545 | 3 | 23.8% | **247,931.0** |
| 2 | `NavierStokes/AxisWeightEstimates.lean` | 613 | 39 | 51 | 2 | 28.2% | **6,695.5** |
| 3 | `NavierStokes/SimilarityCoordinates.lean` | 559 | 39 | 44 | 2 | **46.2%** | **6,075.0** |
| 4 | `NavierStokes/PressureDatum.lean` | 455 | 48 | 23 | 2 | **60.4%** | **4,835.5** |
| 5 | `NavierStokes/SlotGeometry.lean` | 477 | 35 | 25 | 2 | 22.9% | **4,607.5** |
| 6 | `NavierStokes/FlatKernelBounds.lean` | 442 | 36 | 12 | 1 | 38.9% | **4,361.0** |
| 7 | `NavierStokes/RadialModulation.lean` | 423 | 24 | 29 | 2 | **62.5%** | **4,256.0** |
| 8 | `NavierStokes/LoopMoments.lean` | 315 | 31 | 3 | 1 | **74.2%** | **2,751.5** |

---

## 3. Parser Edge Cases Discovered & Hardened in `annealer/proof.py` + `annealer/syntax.py`

Running the parser over these files turned up five kinds of syntax it handled wrongly. Each now has a regression test in `tests/test_research_lean4_parser.py` (7 tests, all passing). The "found in" counts below were not rerun:

1. **Equation-compiler pattern-matching theorems (`assign_sep = ""`) swallowing inner `have ih :=`:**
   - *Found in:* 24 theorems in `tristanbuckmaster/navier-stokes` (e.g., `Breakdown/CellReduction/InstPressureRegular.lean:norm_pow_sub_pow_le`, `PotPressureDecayProfile.lean:exists_upper_lt_one`) + 2 with zero `:=` anywhere (`PicardDerivBound.lean:picardIter_self`, `SpectralBlocks.lean:frame_meas`).
   - *Bug:* `find_top_level(rest, ":=")` previously matched `:=` inside a pattern arm (`| n + 1 => by have ih := ...`), corrupting `Decl.signature` with half the proof body, while wrapped absolute-value bars (`|a - b| <= ... := by`) and `match J with | .succ ... => ... := by` (`Euler/H6Pressure.lean:blockNorm_succ`) legitimately contain `|` inside signatures.
   - *Fix:* Added `_find_eqn_compiler_split()` + `Decl.assign_sep` (`":="` vs `""`), distinguishing `| pat =>` arms (outside `match ... with`, with top-level `=>` before `:=`) from `|a - b|` absolute values and return-type `match` expressions.
2. **5,052 declaration-scoped `<cmd> ... in` prefixes (`omit [...] in`, `open ... in`, `include ... in`, `attribute ... in`) + accidental leading indent:**
   - *Found in:* `957` theorems in Buckmaster and `4,095` theorems in OpenAI (including `omit [CharZero K] in\n theorem convolution_split` indented by 1 space in `NavierStokes/PositiveAxisSystem.lean:271`).
   - *Bug:* Previously split `<cmd> ... in` into a detached chunk before `Decl`, causing `extract_have` to insert new lemmas *between* `omit/open ... in` and its theorem, and `delete_decl`/`inline_decl` to leave dangling `... in` syntax errors. (`set_option ... in` is intentionally kept separate so `Config.forbidden` never trips on pre-existing options.)
   - *Fix:* Merged declaration-scoped `open/omit/include/attribute ... in` prefixes, interleaved docstrings/comments, balanced nested `@[...]` attributes (`@[to_additive (attr := simp)]`), and `scoped`/`local`/`nonrec` modifiers into `Decl.prefix`.
3. **Column-0 trailing `where` blocks:**
   - *Found in:* `Breakdown/Torus/StatementsForce.lean:55` (`where\n  measurableSet_cell : ...`).
   - *Fix:* Attached column-0 `where` segments onto their parent declaration and guarded `Decl.is_tactic()` so tactic-line rewrites never orphan or overwrite `where` definitions.
4. **Nested block comments `/- ... /- ... -/ ... -/` & strings inside `strip_comments`, `find_top_level`, and `match_bracket`.**
5. **Universe parameter suffixes (`theorem foo.{u, v}`) & anonymous-constructor tactics (`⟨9 + b.val, by omega⟩` in `AssemblyEliminationStage.lean`).**
