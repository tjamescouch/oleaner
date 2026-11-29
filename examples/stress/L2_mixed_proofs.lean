import Mathlib

theorem L2 (a b c : ℝ) : a * b + b * c + c * a ≤ a ^ 2 + b ^ 2 + c ^ 2 := by
  have h1 : 2 * (a * b) ≤ a ^ 2 + b ^ 2 := by
    have hsq : 0 ≤ (a - b) ^ 2 := sq_nonneg (a - b)
    linarith
  have h2 : 2 * (b * c) ≤ b ^ 2 + c ^ 2 := by
    nlinarith [sq_nonneg (b - c)]
  have h3 : 2 * (c * a) ≤ c ^ 2 + a ^ 2 := by
    linarith [sq_nonneg (c - a)]
  linarith
