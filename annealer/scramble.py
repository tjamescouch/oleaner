"""Scrambler and automation probe.

scramble: inline every theorem (other than the target) into its users, until
only the target remains as one monolithic proof full of nested `have`s.
This produces a "scrambled cube" whose solved state (the original lemma
structure) is known -- ground truth for evaluating the annealer.

probe: for each theorem, ask whether any configured automation tactic closes
its statement on its own. Theorems that resist all of them are the residue:
the steps that carry the idea.
"""
from __future__ import annotations

from dataclasses import dataclass

from .checker import Checker
from .moves import Move, inline_decl
from .proof import LeanFile


def scramble(f: LeanFile, target: str, checker: Checker | None = None, verbose=print) -> LeanFile:
    cur = f
    progress = True
    while progress:
        progress = False
        # inline the earliest-defined used lemma first (leaves of the dependency DAG
        # appear first in a Lean file)
        for d in cur.decls():
            if d.name == target or not cur.users(d.name):
                continue
            res = inline_decl(cur.clone(), Move("inline_decl", d.name, {"protected": target}))
            if res is None:
                continue
            cand, _ = res
            if checker is not None:
                r = checker.check(cand.render())
                if not r.ok:
                    verbose(f"  inline {d.name}: kernel rejected ({(r.errors or [''])[0][:200]})")
                    continue
            verbose(f"  inlined {d.name}")
            cur = cand
            progress = True
            break
    return cur


@dataclass
class ProbeResult:
    name: str
    closed_by: str | None     # tactic that closes it, or None (an "idea")
    tokens: int


def probe(f: LeanFile, checker: Checker, tactics: list[str]) -> list[ProbeResult]:
    from .syntax import tokens
    out = []
    for d in f.decls():
        closed = None
        for t in tactics:
            cand = f.clone()
            cand.get(d.name).set_body(" by " + t)
            if checker.check(cand.render()).ok:
                closed = t
                break
        out.append(ProbeResult(d.name, closed, len(tokens(d.signature + d.body))))
    return out
