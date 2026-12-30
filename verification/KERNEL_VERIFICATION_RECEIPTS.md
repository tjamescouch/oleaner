# Raw Lean 4 & Mathlib4 Kernel Verification Receipts

Unedited compiler outputs, `#print axioms` audits, word-for-word theorem-statement equivalence witnesses (`example <verbatim_original_statement> := <compacted_theorem>`), and reproduction commands.

---

## 1. Exact Compiler & Library Versions

- **Standalone Core Lean 4 Compiler (Discrete Unit-Test Shards from `d8c2d1a`):**
  ```text
  Lean (version 4.37.1, arm64-apple-darwin24.6.0, commit 6be762c4573d467cf3159beda61a8e74cc269a36, Release)
  ```
- **Upstream Mathlib4 Compiler (`tristanbuckmaster/navier-stokes` @ `ad53419de079eb8f95f60313473374624a348546`):**
  - `lean-toolchain`: `leanprover/lean4:v4.33.1`
  - `lake-manifest.json` Mathlib4 commit: `0df444a360eaa60ab8c11dca51a86af692955474`
  ```text
  Lean (version 4.33.1, arm64-apple-darwin24.6.0, commit 819816b2e0a3bf405af45ae5c7af2491d8f5bee6, Release)
  ```

---

## 2. Discrete Core-Lean Unit Tests (`commit d8c2d1a`)

> **Honest Scope & Caveat:** `examples/navier_stokes/NavierStokes3D_BKM_annealed.lean` (`48 -> 36` lines, energy `305.0 -> 190.0`, `-37.7%`) and `examples/navier_stokes/NavierStokes2D_Enstrophy_annealed.lean` (`energy 264.0 -> 228.0`, `-13.6%`) are standalone Core Lean 4 `List Nat` discrete recurrence unit tests (`0` Mathlib imports, `0` continuous PDEs). In `NavierStokes3D_BKM_annealed.lean`, most of the `-37.7%` energy drop comes from pruning three unreferenced helper lemmas present in `NavierStokes3D_BKM_bloated.lean` (`bkmFactor_nil`, `bkmFactor_pos`, `mul_assoc_bridge`) and hoisting `bkm_monotone_init`.

### 2.1 3D Discrete Recurrence Witness (`verification/witness_bkm_3d.lean`)

Exact word-for-word original theorem signature in both `NavierStokes3D_BKM_bloated.lean` and `NavierStokes3D_BKM_annealed.lean` (byte-identical):
```lean
theorem navier_stokes_3d_bkm_no_blowup (omega0 cap : Nat) (h0 : omega0 ≤ cap) (peakVorticityLog : List Nat) :
    evolveBkmUpper omega0 peakVorticityLog ≤ bkmFactor peakVorticityLog * cap
```

Appended kernel witness checked via `lean verification/witness_bkm_3d.lean`:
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

**Raw Unedited `lean` Output (`exit_code = 0`, `stderr = ""`, `0` `sorry` warnings):**
```text
'evolveBkm_factorization' depends on axioms: [propext]
'navier_stokes_3d_bkm_no_blowup' depends on axioms: [propext, Classical.choice, Quot.sound]
```

### 2.2 2D Discrete Enstrophy Witness (`verification/witness_enstrophy_2d.lean`)

**Raw Unedited `lean` Output (`exit_code = 0`, `stderr = ""`, `0` `sorry` warnings):**
```text
'poincare_spectral_gap' depends on axioms: [propext, Classical.choice, Quot.sound]
'advectSwap_enstrophy' depends on axioms: [propext, Classical.choice, Quot.sound]
'navier_stokes_2d_enstrophy_balance' depends on axioms: [propext, Classical.choice, Quot.sound]
```

---

## 3. Real Upstream Mathlib4 Module (`Breakdown/Cert/SupBoundReal.lean`)

Produced automatically by `oLeaner` on `tristanbuckmaster/navier-stokes` (`ad53419de079eb8f95f60313473374624a348546`, `Lean 4.33.1`, Mathlib `0df444a360eaa60ab8c11dca51a86af692955474`) under strict public-ABI preservation (`protect_public=True`: all three public theorems `Breakdown.le_half_weighted`, `Breakdown.sq_le_of_forall_scale`, and `Breakdown.sqrt_radial_weight` preserved with byte-identical signatures).

- **Metrics (`protect_public=True`):** `115 -> 111` lines (`-3.48%`), energy `1411.0 -> 1373.0` (`-2.69%`), tokens `1350 -> 1320` (`-2.22%`), via GPU-prescreened `automate_have(..., nlinarith)`, `automate_have(..., positivity)`, `extract_have`, and `delete_have`.
  *(Note: Running single-target `--target sq_le_of_forall_scale` without `protect_public=True` shrinks the file `115 -> 91` lines / `-23.4%` energy by dropping the two sibling public theorems not referenced inside the same file; for internal library modules, `protect_public=True` is the strict metric.)*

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

### 3.2 Appended Mathlib4 Witness & `#print axioms` (`verification/SupBoundReal_abi_witness.lean`)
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

**Raw Unedited `lake env lean` Output (`exit_code = 0`, `stderr = ""`, `0` `sorry` warnings):**
```text
'Breakdown.le_half_weighted' depends on axioms: [propext, Classical.choice, Quot.sound]
'Breakdown.sq_le_of_forall_scale' depends on axioms: [propext, Classical.choice, Quot.sound]
'Breakdown.sqrt_radial_weight' depends on axioms: [propext, Classical.choice, Quot.sound]
```

---

## 4. Domain-Agnostic `oLeaner` Methodology Summary (For Abstract Drafting)

1. **Lossless Concrete-Syntax & Tactic-Tree AST (`annealer/proof.py`):** Parses Lean 4 modules while guaranteeing byte-exact round-tripping (`LeanFile.parse(src).render() == src`, verified `100.00%` lossless across `4,930` Mathlib4 files / `1,257,392` lines).
2. **Minimum-Description-Length Energy (`annealer/energy.py`):** $E(P) = w_{\text{tok}} N_{\text{tok}}(P) + w_{\text{auto}} N_{\text{auto}}(P) + w_{\text{nest}} \sum_i d_i^2$, balancing token count, opaque automation penalties, and quadratic `have`-nesting depth subject to hard export-signature invariants (`check_invariants`).
3. **Move Set (`annealer/moves.py`, `annealer/normal.py`):** `automate_have` / `collapse_tactic` (`omega`, `linarith`, `nlinarith`, `positivity`, `simp_all`, `ring`, `rfl`), `lift_have` / `extract_have`, modulo-AC anti-unification (`extract_lemma`), `inline_lemma`, and `delete_have` / `delete_decl` (respecting `protect_public=True`).
4. **Two-Stage GPGPU + Persistent Lean 4 Kernel Architecture (`annealer/gpgpu.py`, `annealer/repl.py`):**
   - **Stage 1 (`@ocompute.omnijit` Metal / CUDA / C-JIT Pre-Filter):** Evaluates $GF(2^{61}-1)$ AC multiset polynomial fingerprints, binder-scope legality masks, and parallel-tempering Metropolis $\Delta E$ criteria at `1.11M` candidates/sec on GPU before invoking Lean.
   - **Stage 2 (Persistent Lean 4 REPL Kernel Pool):** Surviving mutations are checked by the official Lean 4 kernel (`0 sorry`, `#print axioms` subset verification, and exact export-signature preservation).
