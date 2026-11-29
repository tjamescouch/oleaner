/-
Toy target for lean-annealer. Core Lean 4 only, no Mathlib.

A hand-rolled list append and reverse, and the theorem that reverse is an
involution. The lemma structure is the "solved cube":

  app_nil_left, rev_single   -- glue: closed by `rfl`
  app_nil, app_assoc         -- need induction: ideas
  rev_app                    -- the key idea: reverse is an anti-homomorphism
  rev_rev                    -- the target

Pipeline: scramble (inline everything into rev_rev), then anneal, and see
whether something like this structure comes back.
-/

def app : List Nat → List Nat → List Nat
  | [], ys => ys
  | x :: xs, ys => x :: app xs ys

def rev : List Nat → List Nat
  | [] => []
  | x :: xs => app (rev xs) [x]

theorem app_nil_left (ys : List Nat) : app [] ys = ys := rfl

theorem rev_single (x : Nat) : rev [x] = [x] := rfl

theorem app_nil (xs : List Nat) : app xs [] = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [app, ih]

theorem app_assoc (xs ys zs : List Nat) : app (app xs ys) zs = app xs (app ys zs) := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [app, ih]

theorem rev_app (xs ys : List Nat) : rev (app xs ys) = app (rev ys) (rev xs) := by
  induction xs with
  | nil => simp [app_nil_left, rev, app_nil]
  | cons x xs ih => simp [app, rev, ih, app_assoc]

theorem rev_rev (xs : List Nat) : rev (rev xs) = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [rev, rev_app, ih, rev_single, app]
