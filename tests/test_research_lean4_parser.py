"""Regression & dogfood tests for real 600K+ line research Lean 4 syntax quirks
discovered in tristanbuckmaster/navier-stokes and openai/NavierStokesAndEuler."""
from __future__ import annotations

from annealer.anneal import check_invariants
from annealer.config import Config
from annealer.moves import Move
from annealer.proof import LeanFile
from annealer.syntax import find_top_level, match_bracket, strip_comments


def test_nested_block_comments_and_strings_in_syntax():
    src = '-- line comment with /- fake block start and := (\n/- outer /- inner := ( -/ still comment -/ x := ":= ("'
    cleaned = strip_comments(src)
    assert "outer" not in cleaned and "fake" not in cleaned
    assert 'x := ":= ("' in cleaned
    real_assign = src.index("x :=") + 2
    assert find_top_level(src, ":=") == real_assign
    expr = "(a /- ( -/ + b) + c"
    assert match_bracket(expr, 0) == expr.index(")")


def test_eqn_compiler_theorems_do_not_swallow_inner_have_assign():
    # Real pattern from tristanbuckmaster/navier-stokes Breakdown/CellReduction/InstPressureRegular.lean
    # and Breakdown/CertTorus/PicardDerivBound.lean (zero top-level `:=`)
    src = (
        "import Mathlib\n\n"
        "theorem norm_pow_sub_pow_le (a b : ℂ) (ha : ‖a‖ ≤ 1) (hb : ‖b‖ ≤ 1) :\n"
        "    ∀ n : ℕ, ‖a ^ n - b ^ n‖ ≤ n * ‖a - b‖\n"
        "  | 0 => by simp\n"
        "  | n + 1 => by\n"
        "    have ih := norm_pow_sub_pow_le a b ha hb n\n"
        "    exact ih\n\n"
        "theorem picardIter_self (x : Nat) : ∀ n : Nat, x = x\n"
        "  | 0 => rfl\n"
        "  | n + 1 => rfl\n\n"
        "theorem simple_add (n : ℕ) : n + 0 = n := by\n"
        "  simp\n"
    )
    lf = LeanFile.parse(src)
    assert lf.render() == src
    assert lf.names() == ["norm_pow_sub_pow_le", "picardIter_self", "simple_add"]

    d = lf.get("norm_pow_sub_pow_le")
    assert d is not None
    assert d.assign_sep == ""
    assert "| 0 =>" not in d.signature
    assert "have ih" not in d.signature
    assert d.body.lstrip().startswith("| 0 =>")
    assert not d.is_tactic()

    # Automating an equation-compiler decl converts it cleanly to `:= by <tac>` without corrupting signature!
    lf2, _ = Move("automate_decl", "norm_pow_sub_pow_le", {"tactic": "simp"}).apply(lf)
    d2 = lf2.get("norm_pow_sub_pow_le")
    assert d2.assign_sep == ":="
    assert "∀ n : ℕ, ‖a ^ n - b ^ n‖ ≤ n * ‖a - b‖ := by simp" in d2.render()

    # Dead equation-compiler theorem can be deleted cleanly while keeping invariants intact
    lf3, _ = Move("delete_decl", "picardIter_self", {"protected": "simple_add"}).apply(lf)
    assert "picardIter_self" not in lf3.names()
    assert check_invariants(lf, lf3, "simple_add", Config()) is None


def test_match_in_return_type_still_parses_as_tactic_decl():
    # Real pattern from openai/NavierStokesAndEuler Euler/H6Pressure.lean (`blockNorm_succ`)
    src = (
        "theorem blockNorm_succ (J : Nat) (q n : Nat) :\n"
        "    blockNorm J q (n + 1) =\n"
        "      match J with\n"
        "      | 0 => 0\n"
        "      | k + 1 => k := by\n"
        "  cases J <;> rfl\n"
    )
    lf = LeanFile.parse(src)
    assert lf.render() == src
    assert lf.names() == ["blockNorm_succ"]
    d = lf.get("blockNorm_succ")
    assert d is not None and d.assign_sep == ":=" and d.is_tactic()
    assert "match J with" in d.signature


def test_decl_scoped_in_commands_and_indented_theorem_roundtrip_and_moves():
    # Real patterns from openai/NavierStokesAndEuler NavierStokes/PositiveAxisSystem.lean
    # and Buckmaster Breakdown/CellReduction/AdjointPinCharge.lean
    src = (
        "open Internal.Slice in\n"
        "@[simp, to_additive (attr := simp)]\n"
        "/-- Docstring after attributes and open-in. -/\n"
        "private noncomputable lemma helper_one (n : Nat) : n = n := by\n"
        "  have h : n = n := by rfl\n"
        "  exact h\n\n"
        "omit [CharZero K] in\n"
        " theorem convolution_split {n : Nat} (hn : 0 < n) : n = n := by\n"
        "  exact helper_one n\n"
    )
    lf = LeanFile.parse(src)
    assert lf.render() == src
    assert lf.names() == ["helper_one", "convolution_split"]
    h1 = lf.get("helper_one")
    assert "open Internal.Slice in" in h1.prefix
    assert "@[simp, to_additive (attr := simp)]" in h1.prefix

    res = Move("extract_have", "helper_one", {"have": 0, "fresh": True}).apply(lf)
    assert res is not None
    lf2, _ = res
    rendered = lf2.render()
    assert rendered.index("theorem helper_one_h") < rendered.index("open Internal.Slice in")
    assert check_invariants(lf, lf2, "convolution_split", Config()) is None

    unused_src = src + "\nomit [CharZero K] in\ntheorem dead_lem (x : Nat) : x = x := rfl\n"
    lf3 = LeanFile.parse(unused_src)
    assert lf3.render() == unused_src
    lf4, _ = Move("delete_decl", "dead_lem", {"protected": "convolution_split"}).apply(lf3)
    assert "dead_lem" not in lf4.render()
    assert lf4.render().count("omit [CharZero K] in") == 1
    assert check_invariants(lf3, lf4, "convolution_split", Config()) is None


def test_where_clause_theorems_stay_attached_and_protect_where_block():
    # Real pattern from tristanbuckmaster/navier-stokes Breakdown/Torus/StatementsForce.lean
    src = (
        "theorem cell_integral_eq (x : Nat) : x = x := by\n"
        "  exact aux\n"
        "where\n"
        "  aux : x = x := rfl\n\n"
        "theorem after_where (y : Nat) : y = y := by\n"
        "  rfl\n"
    )
    lf = LeanFile.parse(src)
    assert lf.render() == src
    assert lf.names() == ["cell_integral_eq", "after_where"]
    d = lf.get("cell_integral_eq")
    assert "where\n  aux" in d.body
    assert not d.is_tactic()  # tactic-line rewrites disabled so `where` block cannot be mangled


def test_universe_params_and_anonymous_constructor_by_in_signature():
    # Real pattern from Buckmaster AssemblyEliminationStage.lean (`f ⟨9 + b.val, by omega⟩`) + universe params
    src = (
        "scoped theorem sum_split.{u} {M : Type u} (n : Fin 12) :\n"
        "    n = ⟨n.val, by have h := n.isLt; omega⟩ := by\n"
        "  ext; rfl\n"
    )
    lf = LeanFile.parse(src)
    assert lf.render() == src
    assert lf.names() == ["sum_split"]
    d = lf.get("sum_split")
    binders, typ = d.binders_and_type()
    assert len(binders) == 2
    assert "by have h := n.isLt; omega" in typ


def test_multiline_abs_value_bar_in_signature_not_confused_with_eqn_compiler():
    src = (
        "theorem abs_diff_le (a b : Int) :\n"
        "    |a - b| ≤ |a| + |b| := by\n"
        "  omega\n"
    )
    lf = LeanFile.parse(src)
    assert lf.render() == src
    d = lf.get("abs_diff_le")
    assert d is not None and d.assign_sep == ":=" and d.is_tactic()
    binders, typ = d.binders_and_type()
    assert len(binders) == 1 and "|a - b|" in typ
