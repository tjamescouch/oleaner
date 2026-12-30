# Lean 4 and Mathlib4 check outputs

Lean outputs, `#print axioms` results, statement witnesses (`example <original statement> := <compacted theorem>`), and reproduction commands.

**Last rerun: 2026-12-30.** `verification/reproduce_receipts.sh` was run with Lean 4.37.1, and `SupBoundReal_abi_witness.lean` was run with `lake env lean` in a checkout of `tristanbuckmaster/navier-stokes` at the commit below. The outputs quoted in sections 2 and 3 matched.

What these receipts show: the listed files are accepted by Lean, and the listed theorems have the stated signatures and axioms. What they do not show: how the compacted files were produced, or that the compaction is useful.

---

## 1. Exact Compiler & Library Versions

- **Core Lean 4 (toy `List Nat` files from `d8c2d1a`):**
  ```text
  Lean (version 4.37.1, arm64-apple-darwin24.6.0, commit 6be762c4573d467cf3159beda61a8e74cc269a36, Release)
  ```
- **Lean used for the Mathlib file (`tristanbuckmaster/navier-stokes` @ `ad53419de079eb8f95f60313473374624a348546`):**
  - `lean-toolchain`: `leanprover/lean4:v4.33.1`
  - `lake-manifest.json` Mathlib4 commit: `0df444a360eaa60ab8c11dca51a86af692955474`
  ```text
  Lean (version 4.33.1, arm64-apple-darwin24.6.0, commit 819816b2e0a3bf405af45ae5c7af2491d8f5bee6, Release)
  ```

---

## 2. Toy Core Lean files (`commit d8c2d1a`)

> **Scope.** The files in `examples/navier_stokes/` are Core Lean 4 files about sums and products of `List Nat`. They prove nothing about Navier-Stokes or Beale-Kato-Majda. The names are labels only.
>
> **Energy, measured with `python -m annealer score` at this commit:** `NavierStokes3D_BKM_bloated.lean` 309.0 (48 lines) to `NavierStokes3D_BKM_annealed.lean` 192.0 (36 lines). `NavierStokes2D_Enstrophy.lean` 260.0 to `NavierStokes2D_Enstrophy_annealed.lean` 230.0.
>
> **Deletion baseline.** Deleting the unused lemmas by hand and changing nothing else gives the same scores: 192.0 for 3D (`bkmFactor_nil`, `bkmFactor_pos`, `mul_assoc_bridge`) and 230.0 for 2D (`enstrophy_nil`, `enstrophy_singleton`). So the energy drop in both files is fully explained by removing lemmas nothing uses. Details are in [examples/navier_stokes/README.md](../examples/navier_stokes/README.md).
>
> Earlier text here gave 305.0 to 190.0 and 264.0 to 228.0. The code at `d8c2d1a` gives 305.0 to 190.0 and 258.0 to 228.0. The 264.0 figure is not reproduced.

### 2.1 3D toy file witness (`verification/witness_bkm_3d.lean`)

Target theorem signature, the same text in `NavierStokes3D_BKM_bloated.lean` and `NavierStokes3D_BKM_annealed.lean`:
```lean
theorem navier_stokes_3d_bkm_no_blowup (omega0 cap : Nat) (h0 : omega0 ≤ cap) (peakVorticityLog : List Nat) :
    evolveBkmUpper omega0 peakVorticityLog ≤ bkmFactor peakVorticityLog * cap
```

Witness appended to the annealed file and checked with `lean verification/witness_bkm_3d.lean`:
```lean
example (initOmega : Nat) : ∀ (ws : List Nat),
    evolveBkmUpper initOmega ws = bkmFactor ws * initOmega :=
  evolveBkm_factorization initOmega

example (omega0 cap : Nat) (h0 : omega0 ≤ cap) (peakVorticityLog : List Nat) :
    evolveBkmUpper omega0 peakVorticityLog ≤ bkmFactor peakVorticityLog * cap :=
  navier_stokes_3d_bkm_no_blowup omega0 cap h0 peakVorticityLog

#print axioms evolveBkm_factorization
#print axioms navier_stokes_3d_bkm_no_blowup
```

**`lean` output (exit code 0, no `sorry` warning; same output on the 2026-12-30 rerun):**
```text
'evolveBkm_factorization' depends on axioms: [propext]
'navier_stokes_3d_bkm_no_blowup' depends on axioms: [propext, Classical.choice, Quot.sound]
```

### 2.2 2D toy file witness (`verification/witness_enstrophy_2d.lean`)

**`lean` output (exit code 0, no `sorry` warning; same output on the 2026-12-30 rerun):**
```text
'poincare_spectral_gap' depends on axioms: [propext, Classical.choice, Quot.sound]
'advectSwap_enstrophy' depends on axioms: [propext, Classical.choice, Quot.sound]
'navier_stokes_2d_enstrophy_balance' depends on axioms: [propext, Classical.choice, Quot.sound]
```

---

## 3. One upstream Mathlib4 file (`Breakdown/Cert/SupBoundReal.lean`)

Input: `Breakdown/Cert/SupBoundReal.lean` from `tristanbuckmaster/navier-stokes` (`ad53419de079eb8f95f60313473374624a348546`, Lean 4.33.1, Mathlib `0df444a360eaa60ab8c11dca51a86af692955474`). Output: `verification/SupBoundReal_abi_compacted.lean`.

**Checked on 2026-12-30:**

- Reversing `SupBoundReal_abi.diff` on the compacted file gives the upstream file at that commit exactly.
- `lake env lean verification/SupBoundReal_abi_witness.lean` exits 0 under Lean 4.33.1 with the output quoted in 3.2.
- `115 -> 111` lines (`-3.48%`), energy `1411.0 -> 1373.0` (`-2.69%`, default config), tokens `1350 -> 1320` (`-2.22%`).
- The three public theorems `Breakdown.le_half_weighted`, `Breakdown.sq_le_of_forall_scale` and `Breakdown.sqrt_radial_weight` keep their signatures.

**Caveats:**

- **The output adds a new public theorem, `Breakdown.hpi : 0 < π`.** It was lifted out of two proofs. It is not in the upstream file, so the public interface of the module is not unchanged: there is one more exported name, and it could clash with a name elsewhere in the project. `protect_public` keeps existing public theorems but does not stop new ones from being added. Whether the rest of the upstream project still builds with the compacted file in place was not tested.
- **The run is not recorded.** The `protect_public` option is in the published code (`annealer/config.py`, `annealer/anneal.py`, `annealer/moves.py`) and can be set in a config file. But the command, seed, step count and config that produced this output are not in the repository, and neither is a run log. Earlier text said the moves were "GPU-prescreened". There is no log showing that. Treat the output as not reproducible from the repository until a recorded run regenerates it.
- **The change is small.** Four lines out of 115. Three of the four edits replace an explicit proof with a call to `positivity` or `nlinarith`, which makes the proof shorter but leans more on automation.
- Earlier text also said that a run without `protect_public` shrinks the file to 91 lines by dropping the two sibling public theorems. That output is not in the repository and was not rerun.

### 3.1 Unified Diff (`verification/SupBoundReal_abi.diff`)
```diff
--- /Users/jamescouch/dev/lean-annealer-gpgpu/examples/navier_stokes_upstream/SupBoundReal_abi_original.lean	2026-12-30 15:02:57
+++ /Users/jamescouch/dev/lean-annealer-gpgpu/examples/navier_stokes_upstream/SupBoundReal_abi_compacted.lean	2026-12-30 15:02:57
@@ -12,17 +12,13 @@
   have e : t * (w * y ^ 2) + (t * w)⁻¹ - 2 * y = ((t * w) * y - 1) ^ 2 / (t * w) := by
     field_simp
     ring
-  have h0 : 0 ≤ ((t * w) * y - 1) ^ 2 / (t * w) := div_nonneg (sq_nonneg _) ha.le
+  have h0 : 0 ≤ ((t * w) * y - 1) ^ 2 / (t * w) := by positivity
   linarith
 
 private theorem sq_le_of_forall_t {X P Q : ℝ} (hX : 0 ≤ X) (hP : 0 ≤ P) (hQ : 0 < Q)
     (h : ∀ t : ℝ, 0 < t → X ≤ (t * P + t⁻¹ * Q) / 2) : X ^ 2 ≤ P * Q := by
   refine le_of_not_gt fun hc => ?_
-  have hXp : 0 < X := by
-    rcases hX.lt_or_eq with h1 | h1
-    · exact h1
-    · subst h1
-      nlinarith [mul_nonneg hP hQ.le]
+  have hXp : 0 < X := by nlinarith
   rcases hP.lt_or_eq with hP1 | hP1
   · have ht : 0 < X / P := div_pos hXp hP1
     have h2 := h (X / P) ht
@@ -50,11 +46,12 @@
   sq_le_of_forall_t hX (add_nonneg (mul_nonneg hl.le hI) (div_nonneg hJ hl.le))
     (by positivity) (h l hl)
 
+theorem hpi : 0 < π := Real.pi_pos
+
 theorem sq_le_of_forall_scale {X I J : ℝ} (hX : 0 ≤ X) (hI : 0 ≤ I) (hJ : 0 ≤ J)
     (h : ∀ l : ℝ, 0 < l → ∀ t : ℝ, 0 < t → X ≤ (t * (l * I + J / l) + t⁻¹ * (1 / (4 * π))) / 2) :
     X ^ 2 ≤ (1 / (2 * π)) * Real.sqrt I * Real.sqrt J := by
   have hk := key_bound hX hI hJ h
-  have hpi : 0 < π := Real.pi_pos
   rcases hI.lt_or_eq with hI1 | hI1
   · rcases hJ.lt_or_eq with hJ1 | hJ1
     · have sI : 0 < Real.sqrt I := Real.sqrt_pos.mpr hI1
@@ -104,7 +101,6 @@
 
 theorem sqrt_radial_weight (l : ℝ) (hl : 0 < l) :
     2 * π ^ 2 / Real.sqrt ((l * (4 * π ^ 2)) * (l⁻¹ * (16 * π ^ 4))) = 1 / (4 * π) := by
-  have hpi : 0 < π := Real.pi_pos
   have e : (l * (4 * π ^ 2)) * (l⁻¹ * (16 * π ^ 4)) = (8 * π ^ 3) ^ 2 := by
     field_simp
     ring
```

### 3.2 Mathlib4 witness and `#print axioms` (`verification/SupBoundReal_abi_witness.lean`)
```lean
example {y w t : ℝ} (_hy : 0 ≤ y) (hw : 0 < w) (ht : 0 < t) :
    y ≤ (t * (w * y ^ 2) + (t * w)⁻¹) / 2 :=
  Breakdown.le_half_weighted _hy hw ht

example {X I J : ℝ} (hX : 0 ≤ X) (hI : 0 ≤ I) (hJ : 0 ≤ J)
    (h : ∀ l : ℝ, 0 < l → ∀ t : ℝ, 0 < t → X ≤ (t * (l * I + J / l) + t⁻¹ * (1 / (4 * π))) / 2) :
    X ^ 2 ≤ (1 / (2 * π)) * Real.sqrt I * Real.sqrt J :=
  Breakdown.sq_le_of_forall_scale hX hI hJ h

example (l : ℝ) (hl : 0 < l) :
    2 * π ^ 2 / Real.sqrt ((l * (4 * π ^ 2)) * (l⁻¹ * (16 * π ^ 4))) = 1 / (4 * π) :=
  Breakdown.sqrt_radial_weight l hl

#print axioms Breakdown.le_half_weighted
#print axioms Breakdown.sq_le_of_forall_scale
#print axioms Breakdown.sqrt_radial_weight
```

**`lake env lean` output (exit code 0, no `sorry` warning; same output on the 2026-12-30 rerun):**
```text
'Breakdown.le_half_weighted' depends on axioms: [propext, Classical.choice, Quot.sound]
'Breakdown.sq_le_of_forall_scale' depends on axioms: [propext, Classical.choice, Quot.sound]
'Breakdown.sqrt_radial_weight' depends on axioms: [propext, Classical.choice, Quot.sound]
```

---

## 4. Method summary

1. **Parser (`annealer/proof.py`).** Splits a Lean 4 file into theorem chunks and verbatim text. `LeanFile.parse(src).render() == src` held for 4,930 of 4,930 `.lean` files (2,271 in `tristanbuckmaster/navier-stokes`, 2,659 in `openai/NavierStokesAndEuler`) when rerun on 2026-12-30 with a short loop over local checkouts. There is no script or log for this in the repository. A round trip shows that no text is lost. It does not show that each theorem was split into signature and proof correctly.
2. **Energy (`annealer/energy.py`).** `E = w_tokens * tokens + sum of automation surcharges + w_nesting * sum over haves of (depth + 1) + w_decl * theorems`. The nesting term is linear in depth. This is a heuristic score, not a formal description length.
3. **Moves (`annealer/moves.py`, `annealer/normal.py`).** `automate_have`, `automate_decl`, `extract_have`, `inline_decl`, `generalize` (anti-unification modulo AC of `+` and `*`), `dedup`, `unalias`, `delete_have`, `delete_step`, `inline_have`, `automate_branch_have`, `collapse_suffix`, `delete_decl`, and the LLM move `replace_decl`.
4. **Optional prefilter and parallel checking (`annealer/gpgpu.py`, `annealer/cluster_dispatch.py`).**
   - **Prefilter.** Scores candidate moves and compares AC fingerprints computed modulo two 31-bit primes (`2147483647` and `2147483629`) before Lean is called. It runs on NumPy, or through `ocompute` on Metal or a C JIT.
   - **Speed.** One run of `scripts/benchmark_gpgpu.py` on an Apple M3 Ultra on 2026-12-30 (4,096 candidates, 64 replicas) gave about 2.21M candidates/s for the NumPy fallback, 1.27M for Metal, 0.86M for the C JIT and 2.3K for the scalar Python loop. Metal was slower than NumPy. These are single-run timings of the prefilter only, on a batch made by repeating the moves of one small file.
   - **End to end.** In the same script, on scrambled `examples/Rev.lean`, both paths ended at energy 231.0. The parallel path took 20.5 s with four Lean workers and the sequential path 57.1 s with one. The script does not separate the effect of the prefilter from the effect of four workers.
   - **Checking.** `ClusterKernelChecker` runs `lean` or `lake env lean` in several worker threads. It is not a persistent REPL pool. The code does not run `#print axioms` itself. The axiom outputs above come from the witness files.
   - No CUDA run, no run on a second machine and no cluster run is recorded anywhere in the repository.


---

## 5. Recorded `protect_public=True` Mathlib4 runs (`scripts/reproduce_mathlib_v3.py`)

Run on 2026-12-30 against `tristanbuckmaster/navier-stokes` (`ad53419de079eb8f95f60313473374624a348546`, `leanprover/lean4:v4.33.1`, Mathlib `0df444a360eaa60ab8c11dca51a86af692955474`) using 4 `ReplChecker` workers (`lean-repl` `v4.33.0`) followed by standalone `lake env lean` verification. Move-by-move acceptance logs are recorded in `verification/*_v3_anneal.jsonl` and summarized in `verification/v3_mathlib_abi_summary.json`.

Unlike the earlier `SupBoundReal` run in Section 3, these runs add no new public declarations (no `theorem hpi` is introduced), and every original public declaration keeps its exact signature:

| Module | Public theorems preserved | Lines | Tokens | Heuristic energy `E` | Standalone `lake env lean` |
|---|---|---|---|---|---|
| `Breakdown/Cert/SupBoundReal.lean` | `le_half_weighted`, `sq_le_of_forall_scale`, `sqrt_radial_weight` | `115 -> 101` (`-12.17%`) | `1350 -> 1223` (`-9.41%`) | `1424.5 -> 1280.0` (`-10.14%`) | exit `0`, no `sorry`, `[propext, Classical.choice, Quot.sound]` |
| `Breakdown/Spectral/ProjectionAlgebra.lean` | `idempotent_of_bounds`, `map_comm_of_bounds` | `97 -> 93` (`-4.12%`) | `1638 -> 1607` (`-1.89%`) | `1669.5 -> 1632.5` (`-2.22%`) | exit `0`, no `sorry`, `[propext, Classical.choice, Quot.sound]` |
| `Breakdown/Uniqueness/RegAprioriAuxMildPart2.lean` | `lintegral_weighted_add_lintegral_sq_le` | `142 -> 141` (`-0.70%`) | `2016 -> 1998` (`-0.89%`) | `2139.5 -> 2107.5` (`-1.50%`) | exit `0`, no `sorry`, `[propext, Classical.choice, Quot.sound]` |

Updated diff in `verification/SupBoundReal_abi.diff` (`115 -> 101` lines):
```diff
--- a/lean/Breakdown/Cert/SupBoundReal.lean
+++ b/lean/Breakdown/Cert/SupBoundReal.lean
@@ -8,11 +8,10 @@
 
 theorem le_half_weighted {y w t : ℝ} (_hy : 0 ≤ y) (hw : 0 < w) (ht : 0 < t) :
     y ≤ (t * (w * y ^ 2) + (t * w)⁻¹) / 2 := by
-  have ha : 0 < t * w := mul_pos ht hw
   have e : t * (w * y ^ 2) + (t * w)⁻¹ - 2 * y = ((t * w) * y - 1) ^ 2 / (t * w) := by
     field_simp
     ring
-  have h0 : 0 ≤ ((t * w) * y - 1) ^ 2 / (t * w) := div_nonneg (sq_nonneg _) ha.le
+  have h0 : 0 ≤ ((t * w) * y - 1) ^ 2 / (t * w) := div_nonneg (sq_nonneg _) (mul_pos ht hw).le
   linarith
 
 private theorem sq_le_of_forall_t {X P Q : ℝ} (hX : 0 ≤ X) (hP : 0 ≤ P) (hQ : 0 < Q)
@@ -24,20 +23,11 @@
     · subst h1
       nlinarith [mul_nonneg hP hQ.le]
   rcases hP.lt_or_eq with hP1 | hP1
-  · have ht : 0 < X / P := div_pos hXp hP1
-    have h2 := h (X / P) ht
-    have e1 : X / P * P = X := by field_simp
-    have e2 : (X / P)⁻¹ * Q = P * Q / X := by
-      rw [inv_div]
-      field_simp
-    rw [e1, e2] at h2
-    have h3 : P * Q / X < X := by
-      rw [div_lt_iff₀ hXp]
-      nlinarith
+  · have h2 := h (X / P) (div_pos hXp hP1)
+    field_simp at *
     linarith
   · subst hP1
-    have ht : 0 < Q / X := div_pos hQ hXp
-    have h2 := h (Q / X) ht
+    have h2 := h (Q / X) (div_pos hQ hXp)
     have e2 : (Q / X)⁻¹ * Q = X := by
       rw [inv_div]
       field_simp
@@ -54,21 +44,18 @@
     (h : ∀ l : ℝ, 0 < l → ∀ t : ℝ, 0 < t → X ≤ (t * (l * I + J / l) + t⁻¹ * (1 / (4 * π))) / 2) :
     X ^ 2 ≤ (1 / (2 * π)) * Real.sqrt I * Real.sqrt J := by
   have hk := key_bound hX hI hJ h
-  have hpi : 0 < π := Real.pi_pos
   rcases hI.lt_or_eq with hI1 | hI1
   · rcases hJ.lt_or_eq with hJ1 | hJ1
     · have sI : 0 < Real.sqrt I := Real.sqrt_pos.mpr hI1
       have sJ : 0 < Real.sqrt J := Real.sqrt_pos.mpr hJ1
       have h2 := hk (Real.sqrt J / Real.sqrt I) (div_pos sJ sI)
-      have eI : Real.sqrt I ^ 2 = I := Real.sq_sqrt hI
-      have eJ : Real.sqrt J ^ 2 = J := Real.sq_sqrt hJ
       have e : ∀ a b : ℝ, 0 < a → 0 < b →
           (b / a * a ^ 2 + b ^ 2 / (b / a)) * (1 / (4 * π)) = (1 / (2 * π)) * a * b := by
         intro a b ha hb
         field_simp
         ring
       have e2 := e _ _ sI sJ
-      rw [eI, eJ] at e2
+      rw [(Real.sq_sqrt hI), (Real.sq_sqrt hJ)] at e2
       rw [e2] at h2
       exact h2
     · subst hJ1
@@ -104,7 +91,6 @@
 
 theorem sqrt_radial_weight (l : ℝ) (hl : 0 < l) :
     2 * π ^ 2 / Real.sqrt ((l * (4 * π ^ 2)) * (l⁻¹ * (16 * π ^ 4))) = 1 / (4 * π) := by
-  have hpi : 0 < π := Real.pi_pos
   have e : (l * (4 * π ^ 2)) * (l⁻¹ * (16 * π ^ 4)) = (8 * π ^ 3) ^ 2 := by
     field_simp
     ring
```
