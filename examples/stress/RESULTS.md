# Stress test results

steps=400, config=mathlib.toml

## L1: L1_commuted.lean

**Predicted (round 1):** PARTIAL: the three instances are written in different term orders, so syntactic anti-unification sees three different shapes. Expect up to three separate lemmas, no single shared one.

**Predicted (round 2):** PASS now: AC-normalized shapes group all three; reordered instances get a simpa bridge.

**Actual:** textbook lemma FOUND and shared. E 203.0 → 165.0.

- `L1_h1`: `2 * (x * y) ≤ x ^ 2 + y ^ 2` (mentioned 3×, load-bearing: True)

```lean
theorem L1_h1 (x : ℝ) (y : ℝ) : 2 * (x * y) ≤ x ^ 2 + y ^ 2 := by
  have hsq : 0 ≤ (x - y) ^ 2 := by positivity
  linarith

theorem L1 (a b c : ℝ) : a * b + b * c + c * a ≤ a ^ 2 + b ^ 2 + c ^ 2 := by
  have h1 := @L1_h1 a b
  have h2 : 2 * (b * c) ≤ c ^ 2 + b ^ 2 := by linarith [@L1_h1 b c]
  have h3 : c * a * 2 ≤ c ^ 2 + a ^ 2 := by linarith [@L1_h1 c a]
  linarith
```

## L2: L2_mixed_proofs.lean

**Predicted (round 1):** PASS: same statement shape, different proofs. Generalize keys on statements only, so one shared lemma is expected.

**Predicted (round 2):** PASS, and polish should now also apply the `by positivity` cleanup (E ≤ 115).

**Actual:** textbook lemma FOUND and shared. E 167.0 → 115.0.

- `L2_h1`: `2 * (x * y) ≤ x ^ 2 + y ^ 2` (mentioned 3×, load-bearing: True)

```lean
theorem L2_h1 (x : ℝ) (y : ℝ) : 2 * (x * y) ≤ x ^ 2 + y ^ 2 := by
  have hsq : 0 ≤ (x - y) ^ 2 := by positivity
  linarith

theorem L2 (a b c : ℝ) : a * b + b * c + c * a ≤ a ^ 2 + b ^ 2 + c ^ 2 := by
  have h1 := @L2_h1 a b
  have h2 := @L2_h1 b c
  have h3 := @L2_h1 c a
  linarith
```

## L3: L3_intro_vars.lean

**Predicted (round 1):** FAIL: variables come from `intro`, not theorem binders, so generalize sees no variables and nothing can be extracted. Only automation moves apply.

**Predicted (round 2):** PASS now: intro'd variables are recognized.

**Actual:** textbook lemma FOUND and shared. E 209.0 → 119.0.

- `L3_h1`: `2 * (x * y) ≤ x ^ 2 + y ^ 2` (mentioned 3×, load-bearing: True)

```lean
theorem L3_h1 (x : ℝ) (y : ℝ) : 2 * (x * y) ≤ x ^ 2 + y ^ 2 := by
  have hsq : 0 ≤ (x - y) ^ 2 := by positivity
  linarith

theorem L3 : ∀ a b c : ℝ, a * b + b * c + c * a ≤ a ^ 2 + b ^ 2 + c ^ 2 := by
  intro a b c
  have h1 := @L3_h1 a b
  have h2 := @L3_h1 b c
  have h3 := @L3_h1 c a
  linarith
```

## L4: L4_hypotheses.lean

**Predicted (round 1):** FAIL for the lemma: h1/h2 group, but their proofs need hypotheses (ha, hab, ...) that generalize doesn't abstract, so Lean rejects the lemma. Likely outcome: nlinarith absorbs most of the proof instead.

**Predicted (round 2):** nlinarith still collapses the whole proof (lowest energy). A hypothesis-abstracted lemma may appear mid-run in the log, but not in the final result.

**Actual:** textbook lemma not found as a shared lemma. E 102.0 → 44.0.

- no lemmas extracted

```lean
theorem L4 (a b c : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbc : b ≤ c) : a * a ≤ c * c := by nlinarith
```

## L5: L5_compound_terms.lean

**Predicted (round 1):** FAIL for sharing: one instance is at a compound term ((a + b), c). Generalize only abstracts variables, not terms, so expect two separate lemmas.

**Predicted (round 2):** Unchanged from round 1 (compound-term instance still not matched syntactically); the lemma should now show as load-bearing.

**Actual:** textbook lemma not found as a shared lemma. E 180.0 → 180.0.

- no lemmas extracted

```lean
theorem L5 (a b c : ℝ) :
    2 * ((a + b) * c) ≤ (a + b) ^ 2 + c ^ 2 ∧ 2 * (a * b) ≤ a ^ 2 + b ^ 2 := by
  have h1 : 2 * ((a + b) * c) ≤ (a + b) ^ 2 + c ^ 2 := by
    have hsq : 0 ≤ (a + b - c) ^ 2 := sq_nonneg (a + b - c)
    linarith
  have h2 : 2 * (a * b) ≤ a ^ 2 + b ^ 2 := by
    have hsq : 0 ≤ (a - b) ^ 2 := sq_nonneg (a - b)
    linarith
  exact ⟨h1, h2⟩
```
