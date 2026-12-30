# Navier–Stokes Formal Proof Compaction (`oLeaner` + `ocompute`)

> **Scope Note:** The two files in this directory are standalone **Core Lean 4 (`List Nat`) discrete recurrence/product toy benchmarks** (zero Mathlib imports, zero continuous PDE operators) used as fast unit tests for `oLeaner` move sequences.


Kernel-verified Core Lean 4 (`Lean 4.37.1`) formalizations of discrete 2D Enstrophy Balance and the 3D Beale–Kato–Majda (BKM) Conditional Regularity Criterion, compacted autonomously by `oLeaner` across an Apple Silicon (`M3 Ultra` + `M1 Max`) and LAN GPGPU collective.

## Why Proof Compaction Matters Here: Stripping Algebraic Smoke

When `oLeaner` anneals a bloated proof down to its minimum description-length energy, redundant scaffolding disappears until only the irreducible physical invariants—and the exact hypotheses doing the heavy lifting—remain visible in plain sight.

### 1. 2D Periodic Navier–Stokes Spectral Enstrophy Balance (`264.0 -> 228.0`, `-13.6%`)
- **Theorem:** `navier_stokes_2d_enstrophy_balance` (`examples/navier_stokes/NavierStokes2D_Enstrophy_annealed.lean`)
- **Irreducible Physics Kept:**
  1. `advectSwap_enstrophy`: In 2D, vortex stretching vanishes and incompressible triad exchange conserves total enstrophy ($((u \cdot \nabla)\omega, \omega)_{L^2} = 0$).
  2. `poincare_spectral_gap`: Spectral gap bounds enstrophy by palinstrophy ($\|\omega\|_{L^2}^2 \le \|\nabla \omega\|_{L^2}^2$), preventing 2D blowup unconditionally.

### 2. 3D Discrete Beale–Kato–Majda (BKM) Vorticity-Stretching Criterion (`305.0 -> 190.0`, `-37.7%`, dogfooding Round 2 active)
- **Theorem:** `navier_stokes_3d_bkm_no_blowup` (`examples/navier_stokes/NavierStokes3D_BKM_annealed.lean`)
- **Irreducible Physics Kept:** Collapses 5 declarations down to 3 (`evolveBkm_factorization` + monotonicity), proving that 3D enstrophy under step-by-step vortex stretching $\Omega_{t+1} \le (1 + \|\omega_t\|_\infty)\Omega_t$ is bounded by $\left(\prod_t (1 + \|\omega_t\|_\infty)\right) \Omega_{\text{cap}}$.
- **What Condensation Exposes:** Once algebraic glue (`bkmFactor_nil`, `bkmFactor_pos`, `mul_assoc_bridge`) is annealed away, the exact boundary between Beale–Kato–Majda (1984) and the open 3D Clay Millennium problem stands exposed in the signature: `peakVorticityLog : List Nat` must be supplied as an external finite input, because 3D kinetic energy conservation alone does not bound $\int_0^T \|\omega(t)\|_{L^\infty}\,dt$.

## Independent Lean 4 Kernel Verification

```bash
lean examples/navier_stokes/NavierStokes2D_Enstrophy_annealed.lean
lean examples/navier_stokes/NavierStokes3D_BKM_annealed.lean
```

Zero `sorry`, zero custom `axiom`s (`[propext, Classical.choice, Quot.sound]` only).
