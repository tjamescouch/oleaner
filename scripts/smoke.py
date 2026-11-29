#!/usr/bin/env python3
"""Smoke test: run each layer against real Lean, in order, and say exactly what broke.

    python scripts/smoke.py                       # core Lean only, uses examples/Rev.lean
    python scripts/smoke.py --project ~/my-lake   # also exercise `lake env lean`
    python scripts/smoke.py --project ~/my-lake --repl ~/dev/repl/.lake/build/bin/repl

Each stage prints PASS/FAIL with the first Lean errors. Paste the output back
to Claude if anything fails.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from annealer.anneal import Annealer          # noqa: E402
from annealer.checker import FileChecker, ReplChecker  # noqa: E402
from annealer.config import Config            # noqa: E402
from annealer.proof import Decl, LeanFile     # noqa: E402
from annealer.scramble import probe, scramble  # noqa: E402

EXPECTED = ["app_nil_left", "rev_single", "app_nil", "app_assoc", "rev_app", "rev_rev"]
results: list[tuple[str, bool]] = []


def stage(name):
    def deco(fn):
        def run(*a, **k):
            print(f"\n=== {name}")
            try:
                ok = fn(*a, **k)
            except Exception:
                traceback.print_exc()
                ok = False
            print("PASS" if ok else "FAIL")
            results.append((name, bool(ok)))
            return ok
        return run
    return deco


@stage("1. Lean toolchain")
def s_toolchain(lean_cmd):
    exe = shutil.which(lean_cmd[0]) or lean_cmd[0]
    p = subprocess.run([exe, "--version"], capture_output=True, text=True)
    print(" ", (p.stdout or p.stderr).strip())
    return p.returncode == 0


@stage("2. Toy file checks as written")
def s_original(checker, f):
    r = checker.check(f.render())
    for e in r.errors[:5]:
        print("  ", e)
    print(f"  ({r.seconds:.1f}s)")
    return r.ok


@stage("3. Each move type produces Lean that checks (inline / extract / unalias / automate)")
def s_moves(checker, f):
    from annealer.moves import Move
    from annealer.proof import parse_haves
    ok = True

    def try_(label, res):
        nonlocal ok
        if res is None:
            print(f"  {label}: not applicable (BUG in move code)")
            ok = False
            return None
        g, _ = res
        r = checker.check(g.render())
        print(f"  {label}: {'ok' if r.ok else 'REJECTED'}")
        if not r.ok:
            ok = False
            for e in r.errors[:3]:
                print("     ", e)
            print("      --- offending decls ---")
            for d in g.decls():
                print("     ", d.render().rstrip().replace("\n", "\n      "))
        return g

    g = try_("inline rev_single (term proof into tactic user)",
             Move("inline_decl", "rev_single", {"protected": "rev_rev"}).apply(f))
    g2 = try_("inline app_nil (tactic proof with binders)",
              Move("inline_decl", "app_nil", {"protected": "rev_rev"}).apply(f))
    if g is not None:
        k = [h.name for h in parse_haves(g.get("rev_rev").tactic_lines())].index("rev_single")
        try_("extract rev_single back out", Move("extract_have", "rev_rev", {"have": k}).apply(g))
        g3 = try_("extract with fresh name + alias (`have h := @g`)",
                  Move("extract_have", "rev_rev", {"have": k, "fresh": True}).apply(g))
        if g3 is not None:
            try_("unalias", Move("unalias", "rev_rev", {"alias": 0}).apply(g3))
        try_("automate a have with rfl",
             Move("automate_have", "rev_rev", {"have": k, "tactic": "rfl"}).apply(g))
    try_("automate a glue theorem with rfl",
         Move("automate_decl", "app_nil_left", {"tactic": "rfl"}).apply(f))
    return ok


@stage("4. Scramble: inline every lemma into rev_rev, kernel-checking each step")
def s_scramble(checker, f):
    s = scramble(f, "rev_rev", checker, verbose=lambda m: print(" ", m))
    r = checker.check(s.render())
    print(f"  remaining theorems: {s.names()}  final check: {'ok' if r.ok else r.errors[:2]}")
    (ROOT / "examples" / "Rev_scrambled.lean").write_text(s.render())
    print("  wrote examples/Rev_scrambled.lean")
    return r.ok and s.names() == ["rev_rev"]


@stage("5. Probe: which theorems does automation close on its own?")
def s_probe(checker, f, cfg):
    labels = {}
    for r in probe(f, checker, cfg.tactics):
        labels[r.name] = r.closed_by
        print(f"  {r.name:15s} {'glue (' + r.closed_by + ')' if r.closed_by else 'IDEA'}")
    # expectations are soft: core `simp` may be smarter than we assume
    if labels.get("app_nil_left") is None or labels.get("rev_single") is None:
        print("  unexpected: the rfl facts were not closed by automation")
        return False
    if labels.get("rev_app") is not None:
        print("  note: automation closed rev_app, the toy is easier than intended")
    return True


@stage("6. Short anneal from the scrambled file (rule moves only)")
def s_anneal(checker, cfg):
    src = (ROOT / "examples" / "Rev_scrambled.lean")
    if not src.exists():
        print("  needs stage 4")
        return False
    s = LeanFile.parse(src.read_text())
    cfg.steps = 300
    log = ROOT / "examples" / "Rev_smoke_anneal.jsonl"
    a = Annealer(s, "rev_rev", checker, cfg, None, log)
    best = a.run(lambda i, a: print(f"  step {i:3d} E={a.E:6.1f} decls={len(a.state.decls())} "
                                    f"kernel={a.checker.calls}") if i % 50 == 0 else None)
    out = ROOT / "examples" / "Rev_annealed.lean"
    out.write_text(best.render())
    r = checker.check(best.render())
    print(f"  best E={a.best_E:.1f}  theorems={best.names()}")
    print(f"  stats: {a.stats.by_kind}")
    print(f"  wrote {out.relative_to(ROOT)} (log {log.name})  final check: {'ok' if r.ok else r.errors[:2]}")
    recovered = sorted(best.names()) == sorted(EXPECTED)
    print("  recovered original lemma structure:", recovered)
    return r.ok


MATHLIB_TOY = """import Mathlib

theorem sq_nonneg' (x : ℝ) : 0 ≤ x ^ 2 := by positivity

theorem two_mul_le (a b : ℝ) : 2 * a * b ≤ a ^ 2 + b ^ 2 := by
  nlinarith [sq_nonneg' (a - b)]
"""


@stage("7. Mathlib import works through `lake env lean`")
def s_mathlib(project):
    fc = FileChecker(Path(project), 600)
    r = fc.check(MATHLIB_TOY)
    for e in r.errors[:5]:
        print("  ", e)
    print(f"  ({r.seconds:.1f}s per check -- this is the import cost the REPL avoids)")
    bad = fc.check(MATHLIB_TOY.replace("by positivity", "by rfl"))
    print(f"  broken variant rejected: {not bad.ok}")
    return r.ok and not bad.ok


@stage("8. REPL checker (experimental)")
def s_repl(project, f, repl_bin):
    import time
    rc = ReplChecker(Path(project), "import Mathlib\n", Path(repl_bin), 600)
    try:
        body = MATHLIB_TOY
        t0 = time.time()
        good = rc.check(body)
        t1 = time.time()
        bad = rc.check(body.replace("by positivity", "by rfl"))
        t2 = time.time()
        print(f"  good file: ok={good.ok} {good.errors[:2]}  ({t1 - t0:.2f}s)")
        print(f"  broken file: ok={bad.ok} {bad.errors[:1]}  ({t2 - t1:.2f}s)")
        return good.ok and not bad.ok
    finally:
        rc.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", help="Lake project root to check through `lake env lean`")
    ap.add_argument("--repl", metavar="REPL_BIN", help="built repl binary, e.g. ~/dev/repl/.lake/build/bin/repl")
    ap.add_argument("--lean", default="lean", help="lean executable (bare mode)")
    args = ap.parse_args()

    cfg = Config()
    f = LeanFile.parse((ROOT / "examples" / "Rev.lean").read_text())
    # the core-only toy always runs on bare `lean`; --project adds the Mathlib stages
    checker = FileChecker(None, cfg.check_timeout)
    checker.cmd = [args.lean]
    lean_cmd = [args.lean]

    if not s_toolchain(lean_cmd):
        print("\nNo working Lean; stopping.")
        return 1
    if s_original(checker, f):
        s_moves(checker, f)
        s_scramble(checker, f)
        s_probe(checker, f, cfg)
        s_anneal(checker, cfg)
    if args.project:
        s_mathlib(args.project)
        if args.repl:
            s_repl(args.project, f, args.repl)
    elif args.repl:
        print("\n--repl needs --project")

    print("\n=== summary")
    for name, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  kernel calls: {checker.calls}, total {checker.seconds:.1f}s")
    return 0 if all(ok for _, ok in results) else 1


if __name__ == "__main__":
    sys.exit(main())
