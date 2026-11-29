import Mathlib

/-
A flat proof of  ab + bc + ca ≤ a² + b² + c²,  written the way a prover
might write it: the same argument pasted inline three times, with no lemmas.

Textbook structure (what a good result looks like): one lemma,
  2xy ≤ x² + y²   (from 0 ≤ (x - y)²),
used three times, then summed. Nothing here was produced by the scrambler.
-/

theorem sum_sq_ge (a b c : ℝ) : a * b + b * c + c * a ≤ a ^ 2 + b ^ 2 + c ^ 2 := by
  have h1 : 2 * (a * b) ≤ a ^ 2 + b ^ 2 := by
    have hsq : 0 ≤ (a - b) ^ 2 := sq_nonneg (a - b)
    have hexp : (a - b) ^ 2 = a ^ 2 - 2 * (a * b) + b ^ 2 := by ring
    linarith
  have h2 : 2 * (b * c) ≤ b ^ 2 + c ^ 2 := by
    have hsq : 0 ≤ (b - c) ^ 2 := sq_nonneg (b - c)
    have hexp : (b - c) ^ 2 = b ^ 2 - 2 * (b * c) + c ^ 2 := by ring
    linarith
  have h3 : 2 * (c * a) ≤ c ^ 2 + a ^ 2 := by
    have hsq : 0 ≤ (c - a) ^ 2 := sq_nonneg (c - a)
    have hexp : (c - a) ^ 2 = c ^ 2 - 2 * (c * a) + a ^ 2 := by ring
    linarith
  linarith
