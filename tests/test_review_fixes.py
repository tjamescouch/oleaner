"""Regression tests for confirmed review bugs."""
from __future__ import annotations

from pathlib import Path

from annealer.anneal import Annealer, check_invariants
from annealer.checker import FileChecker, parse_lean_output
from annealer.config import Config
from annealer.moves import Move, enumerate_moves
from annealer.proof import LeanFile, parse_haves
from annealer.spectral_dag import alpha_normalize_proof_body, fiedler_partition_dag
from annealer.syntax import code_text


def test_protect_public_ignores_private_word_in_docstring():
    src = "/-- private notes -/\ntheorem unused_pub : True := trivial\n\ntheorem target : True := trivial\n"
    f = LeanFile.parse(src)
    assert not f.get("unused_pub").is_private()
    g = f.clone()
    g.chunks = [c for c in g.chunks if getattr(c, "name", None) != "unused_pub"]
    assert check_invariants(f, g, "target", Config(protect_public=True)) is not None
    prot = {d.name for d in f.decls() if not d.is_private()}
    deletes = [m for m in enumerate_moves(f, ["trivial"], set(), "target", False, prot) if m.kind == "delete_decl"]
    assert deletes == []


def test_protect_public_still_allows_dropping_private():
    src = "private theorem helper : True := trivial\n\ntheorem target : True := helper\n"
    f = LeanFile.parse(src)
    assert f.get("helper").is_private()
    prot = {d.name for d in f.decls() if not d.is_private()}
    assert "helper" not in prot


def test_forbidden_tokens_ignore_comments_and_strings():
    cfg = Config()
    for src in (
        "theorem t : True := by\n  -- we do not use sorry\n  trivial\n",
        "/-- Does not use sorry. -/\ntheorem t : True := trivial\n",
        "theorem t : True := by\n  -- the axiom of choice is not used\n  trivial\n",
        'theorem t : String := "sorry"\n',
        "theorem t : True := by\n  /- native_decide would be unsound here -/\n  trivial\n",
    ):
        f = LeanFile.parse(src)
        assert check_invariants(f, f, "t", cfg) is None, src
    bad = LeanFile.parse("theorem t : True := sorry\n")
    assert "forbidden" in check_invariants(bad, bad, "t", cfg)
    assert "sorry" not in code_text('have s := "sorry"\n-- sorry\nexact trivial')


def test_indented_namespace_theorems_are_parsed():
    src = "def T := True\nnamespace Foo\n  theorem hidden : T := trivial\ntheorem target : T := hidden\nend Foo\n"
    f = LeanFile.parse(src)
    assert f.render() == src
    assert f.names() == ["hidden", "target"]
    assert f.get("hidden") is not None


def test_untyped_have_is_parsed_and_deletable():
    src = "theorem t : True := by\n  have h := True.intro\n  exact h\n"
    f = LeanFile.parse(src)
    hs = parse_haves(f.get("t").tactic_lines())
    assert len(hs) == 1 and hs[0].name == "h" and hs[0].type == ""
    g, _ = Move("delete_have", "t", {"have": 0}).apply(f)
    assert "have h" not in g.render()
    assert Move("extract_have", "t", {"have": 0}).apply(f) is None


def test_alpha_normalize_renames_all_intro_binders():
    a = alpha_normalize_proof_body("intro x y\nexact y")
    b = alpha_normalize_proof_body("intro u v\nexact v")
    assert a == b
    assert a == "intro _v0 _v1 exact _v1"


def test_fiedler_disconnected_graph_cuts_between_components():
    part = fiedler_partition_dag({"A": [], "B": [], "C": ["A"]})
    assert part.cut_edges == 0
    assert part.conductance == 0.0
    sides = {tuple(part.part_a), tuple(part.part_b)}
    assert ("B",) in sides
    assert ("A", "C") in sides


def test_parse_lean_output_ignores_error_substring_in_warnings():
    assert parse_lean_output("x.lean:1:0: warning: this mentions : error in text", 0).ok
    assert not parse_lean_output("x.lean:3:2: error: unknown identifier 'foo'", 1).ok


def test_filechecker_missing_lean_and_temp_cleanup(tmp_path):
    fc = FileChecker(None, timeout=2)
    work = fc.workdir
    assert work.exists()
    fc.cmd = [str(tmp_path / "no-such-lean")]
    r = fc.check("theorem t : True := trivial\n")
    assert not r.ok
    assert any("not found" in e or "failed to run" in e for e in r.errors)
    fc.close()
    assert not work.exists()


def test_cache_key_includes_toolchain_salt(tmp_path):
    a = FileChecker(None, timeout=2, cache_path=tmp_path / "c.json")
    b = FileChecker(None, timeout=2, cache_path=tmp_path / "c.json")
    try:
        assert a.cache_key("abc") == b.cache_key("abc")
        a.cache_salt = "other-toolchain"
        assert a.cache_key("abc") != b.cache_key("abc")
    finally:
        a.close()
        b.close()


def test_cli_steps_zero_is_honoured(tmp_path):
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parent.parent
    fake = str(root / "tests" / "fake_lean")
    (tmp_path / "lean").symlink_to(fake)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    out = tmp_path / "a.lean"
    r = subprocess.run(
        [sys.executable, "-m", "annealer", "anneal", "examples/Rev.lean", "--target", "rev_rev",
         "-o", str(out), "--steps", "0"],
        cwd=root, env=env, capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    log = out.with_suffix(".jsonl")
    steps = [line for line in log.read_text().splitlines() if '"step":' in line and '"event"' not in line]
    assert steps == []


def test_protect_public_polish_keeps_public_theorem_with_private_docstring():
    src = "/-- private notes -/\ntheorem unused_pub : True := trivial\n\ntheorem target : True := trivial\n"
    f = LeanFile.parse(src)
    cfg = Config(protect_public=True, steps=0, polish_budget=20)
    a = Annealer(f, "target", FileChecker(None, timeout=30), cfg)
    try:
        best = a.run()
        assert "unused_pub" in best.names()
    finally:
        a.checker.close()
