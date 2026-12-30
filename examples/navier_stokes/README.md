# `List Nat` toy examples (named after Navier-Stokes, not about it)

**These files prove nothing about the Navier-Stokes equations, enstrophy, or the Beale-Kato-Majda criterion.** They are Core Lean 4 files about sums and products of lists of natural numbers. There are no Mathlib imports, no real numbers, no functions of space or time, no derivatives and no norms. The theorem and definition names (`navier_stokes_3d_bkm_no_blowup`, `poincare_spectral_gap`, `enstrophy`, and so on) are labels. They were kept only because renaming theorems would change the examples.

They are used as small inputs for the annealer and as test fixtures (`tests/test_navier_stokes_examples.py`).

## What the theorems say

### `NavierStokes2D_Enstrophy*.lean`

- `enstrophy ms` is the sum of the list. `palinstrophy ms` is twice the sum.
- `poincare_spectral_gap`: `s ≤ 2s` for the sum `s` of a list of naturals.
- `advectSwap_enstrophy`: swapping adjacent pairs of a list does not change its sum.
- `navier_stokes_2d_enstrophy_balance`: `(sum after n swaps) + c ≤ 2 * sum + c`. The `viscDiss` argument is added to both sides and plays no role.

### `NavierStokes3D_BKM*.lean`

- `bkmFactor ws` is the product of `(1 + w)` over the list. `evolveBkmUpper x ws` is `x` times that product.
- `navier_stokes_3d_bkm_no_blowup`: if `a ≤ b` then `evolveBkmUpper a ws ≤ bkmFactor ws * b`. This is monotonicity of multiplication on `Nat`.
- `peakVorticityLog : List Nat` is an ordinary list argument. Nothing in the file connects it to vorticity, and the file says nothing about where the open 3D regularity problem lies.

## Energy numbers, compared against deleting unused lemmas

"Energy" is the annealer's own score (`python -m annealer score FILE`, default config). It is a token count plus surcharges. It is not proof length in any standard sense, and a lower score does not mean a shorter or better proof.

Measured at this commit on 2026-12-30:

| File | Lines | Energy |
|---|---:|---:|
| `NavierStokes2D_Enstrophy.lean` (input) | 57 | 260.0 |
| `NavierStokes2D_Enstrophy_annealed.lean` | 52 | 230.0 |
| Input with the two unused lemmas deleted by hand | 52 | 230.0 |
| `NavierStokes3D_BKM_bloated.lean` (input) | 48 | 309.0 |
| `NavierStokes3D_BKM_annealed.lean` | 36 | 192.0 |
| Bloated input with the three unused lemmas deleted by hand | 35 | 192.0 |
| `NavierStokes3D_BKM.lean` (hand-written) | 50 | 303.0 |
| Hand-written file with the same three unused lemmas deleted | 37 | 186.0 |

What this shows:

- **2D.** The whole drop (260.0 to 230.0, 11.5%) comes from deleting `enstrophy_nil` and `enstrophy_singleton`, which nothing uses. The only other change is the order of two theorems. No proof was shortened.
- **3D.** The whole drop (309.0 to 192.0, 37.9%) is matched by deleting `bkmFactor_nil`, `bkmFactor_pos` and `mul_assoc_bridge`, which nothing uses. The annealed file also lifts the inner `have bkm_monotone_init` to a top-level lemma and replaces one term with `by simp_all`. Those two changes do not lower the score below the deletion-only file, and the annealed file is one line longer than it.
- `NavierStokes3D_BKM_bloated.lean` is `NavierStokes3D_BKM.lean` with `bkm_monotone_init` inlined as a `have`. Deleting the unused lemmas from the hand-written file gives 186.0, which is lower than the annealed result.

Earlier versions of this README gave 264.0 to 228.0 (13.6%) and 305.0 to 190.0 (37.7%). At commit `d8c2d1a` the code scores the files 258.0 to 228.0 and 305.0 to 190.0. The 264.0 figure is not reproduced at either commit.

## What has not been shown

- That the annealed files were produced by a particular annealer run. No run log, seed or command is in the repository.
- Any use of a GPU, a second machine or a LAN cluster to produce them. Earlier text said so. There are no logs for it.

## Checking the files

```bash
for f in examples/navier_stokes/*.lean; do lean "$f"; done
```

All five files were checked with Lean 4.37.1 on 2026-12-30: exit code 0, no output. None uses `sorry` or declares an axiom. `#print axioms` output for the annealed files is in [verification/KERNEL_VERIFICATION_RECEIPTS.md](../../verification/KERNEL_VERIFICATION_RECEIPTS.md).
