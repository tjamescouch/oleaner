import Mathlib

theorem L5 (a b c : ℝ) :
    2 * ((a + b) * c) ≤ (a + b) ^ 2 + c ^ 2 ∧ 2 * (a * b) ≤ a ^ 2 + b ^ 2 := by
  have h1 : 2 * ((a + b) * c) ≤ (a + b) ^ 2 + c ^ 2 := by
    have hsq : 0 ≤ (a + b - c) ^ 2 := sq_nonneg (a + b - c)
    linarith
  have h2 : 2 * (a * b) ≤ a ^ 2 + b ^ 2 := by
    have hsq : 0 ≤ (a - b) ^ 2 := sq_nonneg (a - b)
    linarith
  exact ⟨h1, h2⟩
