/-
Toy arithmetic on `List Nat` (Core Lean 4). This is not a formalization of Navier-Stokes
or of the Beale-Kato-Majda criterion. The names are labels only: no PDE is defined here.

`bkmFactor ws` is the product of (1 + w) over the list. `evolveBkmUpper x ws` is x times
that product, defined by recursion. The target theorem says: if a <= b then
`evolveBkmUpper a ws <= bkmFactor ws * b`. It is a monotonicity fact about products of
natural numbers. It says nothing about blowup, vorticity or regularity.
-/

def bkmFactor : List Nat → Nat
  | [] => 1
  | w :: ws => (1 + w) * bkmFactor ws

def evolveBkmUpper (initOmega : Nat) : List Nat → Nat
  | [] => initOmega
  | w :: ws => (1 + w) * evolveBkmUpper initOmega ws

theorem evolveBkm_factorization (initOmega : Nat) : ∀ (ws : List Nat),
    evolveBkmUpper initOmega ws = bkmFactor ws * initOmega
  | [] => by simp [evolveBkmUpper, bkmFactor]
  | w :: ws => by
    have ih := evolveBkm_factorization initOmega ws
    simp [evolveBkmUpper, bkmFactor, ih, Nat.mul_assoc]

theorem navier_stokes_3d_bkm_no_blowup_bkm_monotone_init (a b : Nat) (h : a ≤ b) (ws : List Nat) : evolveBkmUpper a ws ≤ evolveBkmUpper b ws := by
  rw [evolveBkm_factorization a ws, evolveBkm_factorization b ws]
  exact Nat.mul_le_mul_left (bkmFactor ws) h

theorem navier_stokes_3d_bkm_no_blowup (omega0 cap : Nat) (h0 : omega0 ≤ cap) (peakVorticityLog : List Nat) :
    evolveBkmUpper omega0 peakVorticityLog ≤ bkmFactor peakVorticityLog * cap := by
  have bkm_monotone_init := @navier_stokes_3d_bkm_no_blowup_bkm_monotone_init
  have hm : evolveBkmUpper omega0 peakVorticityLog ≤ evolveBkmUpper cap peakVorticityLog := by simp_all
  have hf : evolveBkmUpper cap peakVorticityLog = bkmFactor peakVorticityLog * cap :=
    evolveBkm_factorization cap peakVorticityLog
  omega


section ClaudeExactWitness3D
-- Verbatim theorem signatures from NavierStokes3D_BKM_bloated.lean proved solely by citing compacted theorems:
example (initOmega : Nat) : ∀ (ws : List Nat),
    evolveBkmUpper initOmega ws = bkmFactor ws * initOmega :=
  evolveBkm_factorization initOmega

example (omega0 cap : Nat) (h0 : omega0 ≤ cap) (peakVorticityLog : List Nat) :
    evolveBkmUpper omega0 peakVorticityLog ≤ bkmFactor peakVorticityLog * cap :=
  navier_stokes_3d_bkm_no_blowup omega0 cap h0 peakVorticityLog

#print axioms evolveBkm_factorization
#print axioms navier_stokes_3d_bkm_no_blowup
end ClaudeExactWitness3D
