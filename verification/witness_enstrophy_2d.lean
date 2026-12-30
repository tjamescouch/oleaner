/-
Toy arithmetic on `List Nat` (Core Lean 4). This is not a formalization of Navier-Stokes.
The names are labels only: no PDE, norm or function space is defined in this file.
Definitions:
  1. `enstrophy ms` = the sum of the list
  2. `palinstrophy ms` = twice the sum of the list (so `poincare_spectral_gap` says s <= 2s)
  3. `advectSwap ms` = swap adjacent pairs (`advectSwap_enstrophy`: the sum is unchanged)
  4. `navier_stokes_2d_enstrophy_balance` = (sum after n swaps) + c <= 2 * sum + c, for any c.
-/

def enstrophy : List Nat → Nat
  | [] => 0
  | m :: ms => m + enstrophy ms

def palinstrophy : List Nat → Nat
  | [] => 0
  | m :: ms => (m + m) + palinstrophy ms

def advectSwap : List Nat → List Nat
  | [] => []
  | [a] => [a]
  | a :: b :: rest => b :: a :: advectSwap rest

def evolveAdvect : Nat → List Nat → List Nat
  | 0, ms => ms
  | n + 1, ms => advectSwap (evolveAdvect n ms)

theorem triad_pair_comm (a b c : Nat) : b + (a + c) = a + (b + c) := by
  omega

theorem advectSwap_enstrophy : ∀ (ms : List Nat), enstrophy (advectSwap ms) = enstrophy ms
  | [] => rfl
  | [a] => rfl
  | a :: b :: rest => by
    have ih := advectSwap_enstrophy rest
    simp [advectSwap, enstrophy, ih, triad_pair_comm]

theorem poincare_spectral_gap (ms : List Nat) : enstrophy ms ≤ palinstrophy ms := by
  induction ms with
  | nil => simp [enstrophy, palinstrophy]
  | cons m ms ih =>
    simp [enstrophy, palinstrophy]
    omega

theorem navier_stokes_2d_enstrophy_balance (steps : Nat) (ms : List Nat) (viscDiss : Nat) :
    enstrophy (evolveAdvect steps ms) + viscDiss ≤ palinstrophy ms + viscDiss := by
  have h_adv : enstrophy (evolveAdvect steps ms) = enstrophy ms := by
    induction steps with
    | zero => rfl
    | succ n ih => simp [evolveAdvect, advectSwap_enstrophy, ih]
  have h_poin : enstrophy ms ≤ palinstrophy ms := poincare_spectral_gap ms
  omega


section ClaudeExactWitness2D
-- Verbatim theorem signatures from NavierStokes2D_Enstrophy.lean proved solely by citing compacted theorems:
example (ms : List Nat) : enstrophy ms ≤ palinstrophy ms :=
  poincare_spectral_gap ms

example : ∀ (ms : List Nat), enstrophy (advectSwap ms) = enstrophy ms :=
  advectSwap_enstrophy

example (steps : Nat) (ms : List Nat) (viscDiss : Nat) :
    enstrophy (evolveAdvect steps ms) + viscDiss ≤ palinstrophy ms + viscDiss :=
  navier_stokes_2d_enstrophy_balance steps ms viscDiss

#print axioms poincare_spectral_gap
#print axioms advectSwap_enstrophy
#print axioms navier_stokes_2d_enstrophy_balance
end ClaudeExactWitness2D
