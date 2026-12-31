#!/usr/bin/env python3
"""Stress test: five levels of mess on the same idea, predictions written in advance.

    python3 scripts/stress.py --project ~/dev/annealer_math --repl ~/dev/repl/.lake/build/bin/repl

The PREDICTIONS below were committed before any of these files went through
Lean. Don't edit them after seeing results; add a new column instead.

For each level it reports: does the input compile; energy start -> best; the
lemmas it ended with and how often each is used; whether the textbook lemma
shape appears; and predicted vs actual. Writes examples/stress/RESULTS.md.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from annealer.anneal import Annealer               # noqa: E402
from annealer.checker import FileChecker, ReplChecker  # noqa: E402
from annealer.config import Config                 # noqa: E402
from annealer.moves import _canonical, _var_types  # noqa: E402
from annealer.proof import Decl, LeanFile          # noqa: E402
from annealer.syntax import mentions               # noqa: E402

TEXTBOOK = "2 * (x * y) ≤ x ^ 2 + y ^ 2"          # 2xy ≤ x² + y²


def canon_expected(text: str) -> str:
    from annealer.moves import _canonical
    return _canonical(text, {"x": 0, "y": 0})[0]

# Round 2 predictions, written after round 1 and the matcher/search changes,
# before round 2 was run. Round-1 predictions are left untouched in LEVELS.
ROUND2 = {
    "L1": "PASS now: AC-normalized shapes group all three; reordered instances get a simpa bridge.",
    "L2": "PASS, and polish should now also apply the `by positivity` cleanup (E ≤ 115).",
    "L3": "PASS now: intro'd variables are recognized.",
    "L4": "nlinarith still collapses the whole proof (lowest energy). A hypothesis-abstracted "
          "lemma may appear mid-run in the log, but not in the final result.",
    "L5": "Unchanged from round 1 (compound-term instance still not matched syntactically); "
          "the lemma should now show as load-bearing.",
}

LEVELS = [
    # file, target, expected lemma shape, uses needed, prediction (written before running)
    ("L1_commuted.lean", "L1", TEXTBOOK, 3,
     "PARTIAL: the three instances are written in different term orders, so syntactic "
     "anti-unification sees three different shapes. Expect up to three separate lemmas, "
     "no single shared one."),
    ("L2_mixed_proofs.lean", "L2", TEXTBOOK, 3,
     "PASS: same statement shape, different proofs. Generalize keys on statements only, "
     "so one shared lemma is expected."),
    ("L3_intro_vars.lean", "L3", TEXTBOOK, 3,
     "FAIL: variables come from `intro`, not theorem binders, so generalize sees no "
     "variables and nothing can be extracted. Only automation moves apply."),
    ("L4_hypotheses.lean", "L4", "x * x ≤ y * y", 2,
     "FAIL for the lemma: h1/h2 group, but their proofs need hypotheses (ha, hab, ...) "
     "that generalize doesn't abstract, so Lean rejects the lemma. Likely outcome: "
     "nlinarith absorbs most of the proof instead."),
    ("L5_compound_terms.lean", "L5", TEXTBOOK, 2,
     "FAIL for sharing: one instance is at a compound term ((a + b), c). Generalize only "
     "abstracts variables, not terms, so expect two separate lemmas."),
]


def load_bearing(f: LeanFile, name: str, target: str, checker) -> bool:
    """Does the target break if every line mentioning `name` is removed? (Catches
    lemmas used only through automation, e.g. a context `have` that simp_all uses.)"""
    g = f.clone()
    t = g.get(target)
    lines = t.tactic_lines()
    if lines is None:
        return mentions(t.body, name)
    kept = [l for l in lines if not mentions(l, name)]
    if len(kept) == len(lines):
        return False
    if not any(l.strip() for l in kept):
        return True
    t.set_tactic_lines(kept)
    g.chunks.pop(g.index(name))
    return not checker.check(g.render()).ok


def uses(f: LeanFile, name: str) -> int:
    n = 0
    for d in f.decls():
        if d.name != name:
            n += len([1 for line in (d.signature + d.body).split("\n") if mentions(line, name)])
    return n


def header_of(f: LeanFile) -> str:
    h = ""
    for c in f.chunks:
        if isinstance(c, Decl):
            break
        h += c
    return h


def run_level(file, target, shape, need, args, cfg):
    src = (ROOT / "examples" / "stress" / file).read_text()
    f = LeanFile.parse(src)
    if args.repl:
        checker = ReplChecker(Path(args.project), header_of(f), Path(args.repl), cfg.check_timeout)
    else:
        checker = FileChecker(Path(args.project), cfg.check_timeout)
    base = checker.check(src)
    if not base.ok:
        checker.close()
        return {"compiles": False, "error": (base.errors or ["?"])[0][:400]}
    out = ROOT / "examples" / "stress" / file.replace(".lean", "_annealed.lean")
    a = Annealer(f, target, checker, cfg, None, out.with_suffix(".jsonl"))
    E0 = a.E
    t0 = time.time()
    best = a.run()
    out.write_text(best.render())
    lemmas = []
    found = False
    for d in best.decls():
        if d.name == target:
            continue
        _b, typ = d.binders_and_type()
        c = _canonical(typ, _var_types(d))
        u = uses(best, d.name)
        lb = load_bearing(best, d.name, target, checker)
        lemmas.append((d.name, typ, u, lb))
        if c and c[0] == canon_expected(shape) and (u >= need or (lb and u >= 1)):
            found = True
    checker.close()
    return {"compiles": True, "E0": E0, "E": a.best_E, "lemmas": lemmas, "found": found,
            "seconds": time.time() - t0, "steps": a.stats.proposed, "out": out.name,
            "accepted": a.stats.by_kind}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--repl")
    ap.add_argument("--config", default=str(ROOT / "examples" / "mathlib.toml"))
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--only", help="run a single level, e.g. L3")
    args = ap.parse_args()

    md = ["# Stress test results", "", f"steps={args.steps}, config={Path(args.config).name}", ""]
    for file, target, shape, need, prediction in LEVELS:
        if args.only and args.only != target:
            continue
        cfg = Config.load(args.config)
        cfg.steps = args.steps
        print(f"\n=== {target}  ({file})")
        print(f"  predicted (round 1): {prediction}")
        print(f"  predicted (round 2): {ROUND2[target]}")
        r = run_level(file, target, shape, need, args, cfg)
        md += [f"## {target}: {file}", "", f"**Predicted (round 1):** {prediction}", "",
               f"**Predicted (round 2):** {ROUND2[target]}", ""]
        if not r["compiles"]:
            print(f"  INPUT DOES NOT COMPILE: {r['error']}")
            md += [f"**Input does not compile:** `{r['error']}`", ""]
            continue
        print(f"  E {r['E0']:.1f} -> {r['E']:.1f}   ({r['steps']} steps, {r['seconds']:.1f}s)")
        for name, typ, u, lb in r["lemmas"]:
            print(f"  lemma {name}: {typ}   (mentioned {u}x, load-bearing: {lb})")
        if not r["lemmas"]:
            print("  no lemmas extracted")
        verdict = "textbook lemma FOUND and shared" if r["found"] else "textbook lemma not found as a shared lemma"
        print(f"  actual: {verdict}")
        print(f"  wrote examples/stress/{r['out']}")
        md += [f"**Actual:** {verdict}. E {r['E0']:.1f} → {r['E']:.1f}.", ""]
        md += [f"- `{name}`: `{typ}` (mentioned {u}×, load-bearing: {lb})" for name, typ, u, lb in r["lemmas"]] or ["- no lemmas extracted"]
        md += ["", "```lean", (ROOT / "examples" / "stress" / r["out"]).read_text().split("\n", 1)[1].strip(), "```", ""]
    (ROOT / "examples" / "stress" / "RESULTS.md").write_text("\n".join(md))
    print("\nwrote examples/stress/RESULTS.md")


if __name__ == "__main__":
    main()
