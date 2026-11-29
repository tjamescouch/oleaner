import Mathlib

theorem L4 (a b c : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbc : b ≤ c) : a * a ≤ c * c := by
  have hb : 0 ≤ b := le_trans ha hab
  have h1 : a * a ≤ b * b := by nlinarith
  have h2 : b * b ≤ c * c := by nlinarith
  exact le_trans h1 h2
