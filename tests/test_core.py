from pathlib import Path

import pytest

from annealer.anneal import Annealer, check_invariants
from annealer.checker import MockChecker, parse_lean_output
from annealer.config import Config
from annealer.energy import energy
from annealer.moves import Move, enumerate_moves
from annealer.proof import LeanFile, parse_haves
from annealer.scramble import probe, scramble
from annealer.syntax import parse_binders, reindent, rename, split_forall, tokens

from toy_oracle import oracle

ROOT = Path(__file__).resolve().parent.parent
REV = (ROOT / "examples" / "Rev.lean").read_text()
LEMMAS = ["app_nil_left", "rev_single", "app_nil", "app_assoc", "rev_app", "rev_rev"]


# ---------------------------------------------------------------- syntax
def test_binders():
    bs, rest = parse_binders(" (xs ys : List Nat) {α : Type} [inst : Inhabited α] [DecidableEq α] : P")
    assert [b.kind for b in bs] == ["(", "{", "[", "["]
    assert bs[0].names == ["xs", "ys"] and bs[2].names == ["inst"] and bs[3].names == []
    assert rest.strip() == ": P"


def test_split_forall():
    bs, body = split_forall("∀ (n : Nat) {m : Nat}, n + m = m + n")
    assert len(bs) == 2 and body == "n + m = m + n"
    assert split_forall("n = n") is None


def test_rename_is_whole_word():
    assert rename("simp [app_nil, app_nil_left, Foo.app_nil]", "app_nil", "q") == \
        "simp [q, app_nil_left, Foo.app_nil]"


def test_reindent():
    assert reindent("    a\n      b", 2) == "  a\n    b"


def test_tokens_skip_comments():
    assert tokens("simp -- hello\n/- x y z -/ rfl") == ["simp", "rfl"]


# ---------------------------------------------------------------- parsing
def test_roundtrip_exact():
    assert LeanFile.parse(REV).render() == REV


def test_roundtrip_odd_inputs():
    src = "import Foo\n\n/-- doc -/\n@[simp]\ntheorem  a : 1 = 1 := rfl\n\n#check a\ntheorem b : True := by\n  trivial"
    f = LeanFile.parse(src)
    assert f.render() == src
    assert f.names() == ["a", "b"]
    assert "@[simp]" in f.get("a").prefix


def test_decls_parsed():
    f = LeanFile.parse(REV)
    assert f.names() == LEMMAS
    assert f.get("app_nil_left").is_tactic() is False
    assert f.get("rev_app").binders_and_type()[1] == "rev (app xs ys) = app (rev ys) (rev xs)"


def test_parse_haves():
    lines = ["  have h (n : Nat) : n = n := by", "    rfl", "  have : True := trivial", "  exact h"]
    hs = parse_haves(lines)
    assert [(h.name, h.anonymous, h.type) for h in hs] == [("h", False, "n = n"), ("this", True, "True")]
    assert (hs[0].start, hs[0].end) == (0, 2)


# ---------------------------------------------------------------- oracle sanity
def test_oracle_accepts_original_and_rejects_breakage():
    assert oracle(REV)
    f = LeanFile.parse(REV)
    f.get("app_nil").set_body(" by simp")
    assert not oracle(f.render())


# ---------------------------------------------------------------- scramble / moves
def test_scramble_leaves_only_target():
    f = LeanFile.parse(REV)
    s = scramble(f, "rev_rev", MockChecker(oracle), verbose=lambda *_: None)
    assert s.names() == ["rev_rev"]
    assert oracle(s.render())
    assert energy(s, Config()).total > energy(f, Config()).total


def test_extract_inverts_inline():
    f = LeanFile.parse(REV)
    res = Move("inline_decl", "rev_single", {"protected": "rev_rev"}).apply(f)
    g, touched = res
    assert "rev_single" not in g.names() and touched == {"rev_rev"}
    k = [h.name for h in parse_haves(g.get("rev_rev").tactic_lines())].index("rev_single")
    h2, _ = Move("extract_have", "rev_rev", {"have": k}).apply(g)
    assert set(h2.names()) == set(LEMMAS)
    assert h2.get("rev_single").statement_key() == f.get("rev_single").statement_key()
    assert oracle(h2.render())


def test_fresh_extract_leaves_alias():
    g, _ = Move("inline_decl", "rev_single", {"protected": "rev_rev"}).apply(LeanFile.parse(REV))
    h2, touched = Move("extract_have", "rev_rev", {"have": 0, "fresh": True}).apply(g)
    assert "rev_rev_rev_single" in h2.names()
    assert "have rev_single := @rev_rev_rev_single" in h2.render()
    assert oracle(h2.render())


def test_dedup():
    src = REV.replace("theorem rev_rev", "theorem app_nil_2 (xs : List Nat) : app xs [] = xs := by\n"
                      "  induction xs with\n  | nil => rfl\n  | cons x xs ih => simp [app, ih]\n\n"
                      "theorem rev_rev").replace("simp [rev, rev_app, ih, rev_single, app]",
                                                 "simp [rev, rev_app, ih, rev_single, app, app_nil_2]")
    f = LeanFile.parse(src)
    mv = [m for m in enumerate_moves(f, ["rfl"], set(), "rev_rev") if m.kind == "dedup"]
    assert len(mv) == 1 and mv[0].target == "app_nil_2"
    g, _ = mv[0].apply(f)
    assert "app_nil_2" not in g.render()


def test_automate_decl_and_have():
    f = LeanFile.parse(REV)
    g, _ = Move("automate_decl", "app_nil", {"tactic": "omega"}).apply(f)
    assert g.get("app_nil").body == " by omega"
    s = scramble(f, "rev_rev", None, verbose=lambda *_: None)
    lines = s.get("rev_rev").tactic_lines()
    k = [h.name for h in parse_haves(lines)].index("rev_single")
    g2, _ = Move("automate_have", "rev_rev", {"have": k, "tactic": "rfl"}).apply(s)
    assert "have rev_single (x : Nat) : rev [x] = [x] := by rfl" in g2.render()


def test_inline_term_user():
    src = "theorem a : True := trivial\n\ntheorem b : True := a\n"
    g, _ = Move("inline_decl", "a", {"protected": "b"}).apply(LeanFile.parse(src))
    assert g.render() == "theorem b : True := by\n  have a : True := trivial\n  exact a\n"


def test_replace_decl_rejects_name_collision():
    f = LeanFile.parse(REV)
    assert Move("replace_decl", "app_nil",
                {"text": "theorem app_assoc : True := trivial\ntheorem app_nil (xs : List Nat) : app xs [] = xs := sorry"}).apply(f) is None


# ---------------------------------------------------------------- invariants
def test_invariants():
    f = LeanFile.parse(REV)
    cfg = Config()
    g = f.clone()
    g.get("rev_rev").signature = " (xs : List Nat) : True "
    assert check_invariants(f, g, "rev_rev", cfg) == "target statement changed"
    g = f.clone()
    g.get("app_nil").set_body(" sorry")
    assert "forbidden" in check_invariants(f, g, "rev_rev", cfg)
    g = f.clone()
    g.chunks[1] = g.chunks[1] + "-- edited\n"
    assert check_invariants(f, g, "rev_rev", cfg) == "non-theorem chunks changed"


def test_lean_output_parsing():
    assert parse_lean_output("", 0).ok
    assert not parse_lean_output("x.lean:3:2: error: unknown identifier 'foo'", 1).ok
    assert not parse_lean_output("x.lean:3:2: warning: declaration uses 'sorry'", 0).ok


# ---------------------------------------------------------------- probe & anneal
def test_probe_labels():
    f = LeanFile.parse(REV)
    labels = {r.name: r.closed_by for r in probe(f, MockChecker(oracle), ["simp", "rfl"])}
    assert labels["app_nil_left"] == "rfl" and labels["rev_single"] == "rfl"
    assert labels["rev_app"] is None and labels["app_nil"] is None


@pytest.mark.parametrize("seed", range(6))
def test_anneal_recovers_structure(seed):
    f = LeanFile.parse(REV)
    s = scramble(f, "rev_rev", None, verbose=lambda *_: None)
    cfg = Config(steps=600, seed=seed)
    a = Annealer(s, "rev_rev", MockChecker(oracle), cfg)
    best = a.run()
    assert oracle(best.render())
    assert best.get("rev_rev").statement_key() == f.get("rev_rev").statement_key()
    # it should have pulled the idea lemmas back out as top-level theorems
    stmts = {d.statement_key() for d in best.decls()}
    for name in ["app_nil", "app_assoc", "rev_app"]:
        assert f.get(name).statement_key() in stmts, (seed, best.names())
    assert a.best_E < energy(s, cfg).total
    assert sorted(best.names()) == sorted(LEMMAS), best.names()   # full structure, original names


def test_annealer_never_accepts_kernel_rejects():
    f = LeanFile.parse(REV)
    a = Annealer(f, "rev_rev", MockChecker(lambda src: src == REV), Config(steps=100))
    best = a.run()
    assert best.render() == REV
    assert a.stats.accepted == 0


def test_unalias_restores_name():
    g, _ = Move("inline_decl", "rev_single", {"protected": "rev_rev"}).apply(LeanFile.parse(REV))
    h2, _ = Move("extract_have", "rev_rev", {"have": 0, "fresh": True}).apply(g)
    h3, _ = Move("unalias", "rev_rev", {"alias": 0}).apply(h2)
    assert "rev_single" in h3.names() and "rev_rev_rev_single" not in h3.render()
    assert oracle(h3.render())


def test_llm_proposer_goes_through_kernel():
    import random
    from types import SimpleNamespace
    from annealer.llm import LLMProposer

    reply = ("Sure:\n```lean\ntheorem app_nil (xs : List Nat) : app xs [] = xs := by\n"
             "  induction xs with\n  | nil => rfl\n  | cons x xs ih => simp [app, ih]\n```")

    class FakeMessages:
        def create(self, **kw):
            assert "TARGET theorem" in kw["messages"][0]["content"]
            return SimpleNamespace(content=[SimpleNamespace(type="text", text=reply)])

    prop = LLMProposer("x", client=SimpleNamespace(messages=FakeMessages()))
    f = LeanFile.parse(REV)
    mv = prop.propose(f, "rev_rev", set(LEMMAS) - {"app_nil"}, random.Random(0))
    assert mv.kind == "replace_decl" and mv.target == "app_nil"
    g, _ = mv.apply(f)
    assert oracle(g.render())
    # an LLM reply containing sorry is stopped by the invariants, before Lean
    bad = Move("replace_decl", "app_nil", {"text": "theorem app_nil (xs : List Nat) : app xs [] = xs := sorry"})
    g2, _ = bad.apply(f)
    assert "forbidden" in check_invariants(f, g2, "rev_rev", Config())


def test_cli_end_to_end(tmp_path):
    import subprocess, sys
    fake = str(ROOT / "tests" / "fake_lean")
    import os
    (tmp_path / "lean").symlink_to(fake)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    run = lambda *a: subprocess.run([sys.executable, "-m", "annealer", *a], cwd=ROOT, env=env,
                                    capture_output=True, text=True)
    scr = tmp_path / "s.lean"
    r = run("scramble", "examples/Rev.lean", "--target", "rev_rev", "-o", str(scr), "--check")
    assert r.returncode == 0 and "CHECKS" in r.stdout, r.stdout + r.stderr
    out = tmp_path / "a.lean"
    r = run("anneal", str(scr), "--target", "rev_rev", "-o", str(out), "--steps", "300")
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(LeanFile.parse(out.read_text()).names()) == sorted(LEMMAS)
    r = run("probe", str(out))
    assert "IDEA" in r.stdout and "glue" in r.stdout


def test_no_automation_sidegrades():
    f = LeanFile.parse(REV)
    moves = enumerate_moves(f, ["rfl", "trivial", "simp"], set(), "rev_rev")
    auto = {m.target for m in moves if m.kind == "automate_decl"}
    assert "app_nil_left" not in auto and "rev_single" not in auto   # already `rfl`
    assert "app_nil" in auto


SUMSQ = (ROOT / "examples" / "SumSq.lean").read_text()


def test_generalize_finds_shared_lemma():
    from annealer.moves import have_groups
    f = LeanFile.parse(SUMSQ)
    groups = list(have_groups(f.get("sum_sq_ge")).values())
    assert groups == [[0, 1, 2]]
    g, _ = Move("generalize", "sum_sq_ge", {"haves": [0, 1, 2]}).apply(f)
    r = g.render()
    assert "theorem sum_sq_ge_h1 (x : ℝ) (y : ℝ) : 2 * (x * y) ≤ x ^ 2 + y ^ 2 := by" in r
    assert "have h2 := @sum_sq_ge_h1 b c" in r and "have h3 := @sum_sq_ge_h1 c a" in r
    assert "sq_nonneg (x - y)" in r and "(a - b)" not in r
    assert energy(g, Config()).total < energy(f, Config()).total - 40
    assert check_invariants(f, g, "sum_sq_ge", Config()) is None


def test_generalize_rejects_mismatched_shapes():
    f = LeanFile.parse(SUMSQ)
    assert Move("generalize", "sum_sq_ge", {"haves": [0, 5]}).apply(f) is None
    # a genuinely different shape (not just a reordering) must not join the group
    src = SUMSQ.replace("have h3 : 2 * (c * a) ≤ c ^ 2 + a ^ 2", "have h3 : 2 * (c * a) ≤ c ^ 2 + a ^ 3")
    from annealer.moves import have_groups
    assert sorted(map(len, have_groups(LeanFile.parse(src).get("sum_sq_ge")).values())) == [1, 2]


def test_delete_dead_decl():
    f = LeanFile.parse(REV)
    assert Move("delete_decl", "app_nil", {"protected": "rev_rev"}).apply(f) is None   # still used
    src = REV + "\ntheorem dead (n : Nat) : n = n := rfl\n"
    g, _ = Move("delete_decl", "dead", {"protected": "rev_rev"}).apply(LeanFile.parse(src))
    assert "dead" not in g.names()
    assert Move("delete_decl", "rev_rev", {"protected": "rev_rev"}).apply(f) is None


STRESS = ROOT / "examples" / "stress"


def test_ac_matching_groups_commuted_instances():
    from annealer.moves import have_groups
    f = LeanFile.parse((STRESS / "L1_commuted.lean").read_text())
    assert list(have_groups(f.get("L1")).values()) == [[0, 1, 2]]
    g, _ = Move("generalize", "L1", {"haves": [0, 1, 2], "bridge": "simpa"}).apply(f)
    r = g.render()
    assert "have h1 := @L1_h1 a b" in r
    assert "have h3 : c * a * 2 ≤ c ^ 2 + a ^ 2 := by simpa only" in r and "using @L1_h1 c a" in r
    g2, _ = Move("generalize", "L1", {"haves": [0, 1, 2], "bridge": "linarith"}).apply(f)
    assert "by linarith [@L1_h1 b c]" in g2.render()


def test_intro_variables_are_generalizable():
    from annealer.moves import have_groups
    f = LeanFile.parse((STRESS / "L3_intro_vars.lean").read_text())
    assert list(have_groups(f.get("L3")).values()) == [[0, 1, 2]]
    g, _ = Move("generalize", "L3", {"haves": [0, 1, 2]}).apply(f)
    assert "theorem L3_h1 (x : ℝ) (y : ℝ)" in g.render()


def test_hypothesis_abstraction():
    f = LeanFile.parse((STRESS / "L4_hypotheses.lean").read_text())
    g, _ = Move("generalize", "L4", {"haves": [1, 2], "hyps": True}).apply(f)
    r = g.render()
    assert "theorem L4_h1 (x : ℝ) (y : ℝ) (hyp1 : 0 ≤ x) (hyp2 : x ≤ y) : x * x ≤ y * y" in r
    assert "have h1 := @L4_h1 a b ha hab" in r and "have h2 := @L4_h1 b c hb hbc" in r


def test_compound_terms_stay_separate():
    from annealer.moves import have_groups
    f = LeanFile.parse((STRESS / "L5_compound_terms.lean").read_text())
    assert sorted(map(len, have_groups(f.get("L5")).values())) == [1, 1]


def test_polish_applies_cleanup_to_best():
    import re
    def ok(src):   # positivity closes `0 ≤ _`; no other bare automation works
        for m in re.finditer(r":= by (\w+)\s*$", src, re.M):
            line = src[: m.start()].rsplit("\n", 1)[-1]
            if not (m.group(1) == "positivity" and ": 0 ≤" in line):
                return False
        return "have hsq" in src and all(f"have h{i}" in src for i in (1, 2, 3))
    f = LeanFile.parse(SUMSQ)
    g, _ = Move("generalize", "sum_sq_ge", {"haves": [0, 1, 2]}).apply(f)
    a = Annealer(g, "sum_sq_ge", MockChecker(ok), Config(steps=0, tactics=["positivity", "simp"]))
    a.polish()
    assert "by positivity" in a.best.render() and a.best_E < energy(g, Config()).total
