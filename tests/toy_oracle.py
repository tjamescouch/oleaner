"""A crude stand-in for the Lean kernel on examples/Rev.lean.

It is NOT Lean. It approximates the two things that decide most moves on the
toy file: (1) name resolution -- every lemma a proof script mentions must be a
theorem defined earlier or a `have` in scope, and the facts a step needs must
be available; (2) automation -- a statement can be closed by a bare tactic
only if it is one of the known `rfl` facts. Good enough to exercise the
annealer end to end without a Lean install.
"""
from __future__ import annotations

import re

from annealer.proof import LeanFile, parse_haves, proof_to_lines
from annealer.syntax import normalize_ws, strip_comments

RFL_FACTS = {"app [] ys = ys", "rev [x] = [x]"}
NEEDS = {
    "rev (app xs ys) = app (rev ys) (rev xs)": [
        "app [] ys = ys", "app xs [] = xs", "app (app xs ys) zs = app xs (app ys zs)"],
    "rev (rev xs) = xs": ["rev (app xs ys) = app (rev ys) (rev xs)", "rev [x] = [x]"],
}
ALIAS_RE = re.compile(r"\s*have(?: (\S+))? := @(\S+)\s*$")


def oracle(src: str) -> bool:
    f = LeanFile.parse(src)
    scope: dict[str, str] = {}
    for d in f.decls():
        _b, typ = d.binders_and_type()
        if not check_proof(normalize_ws(typ), d.body, scope):
            return False
        scope[d.name] = normalize_ws(typ)
    return True


def check_proof(stmt: str, proof: str, scope: dict[str, str]) -> bool:
    p = normalize_ws(proof)
    if p == "rfl" or p == "by rfl":
        return stmt in RFL_FACTS
    if re.fullmatch(r"by \S+", p):           # any other bare automation fails here
        return False
    if not p.startswith("by"):
        return False
    lines = proof_to_lines(proof.strip(), 2)
    local = dict(scope)
    consumed: set[int] = set()
    for h in parse_haves(lines):
        consumed.update(range(h.start, h.end))
        if h.type:
            if not check_proof(normalize_ws(h.type), h.proof, local):
                return False
            local[h.name] = normalize_ws(h.type)
        else:
            rhs = normalize_ws(h.proof)
            if rhs.startswith("@"):
                rhs = rhs[1:]
            if rhs in local:
                local[h.name] = local[rhs]
            elif rhs in local.values():
                local[h.name] = rhs
            else:
                return False
    for i, l in enumerate(lines):
        m = ALIAS_RE.match(l)
        if m:
            consumed.add(i)
            if m.group(2) not in local:
                return False
            local[m.group(1) or "this"] = local[m.group(2)]
    script = "\n".join(l for i, l in enumerate(lines) if i not in consumed)
    if not script.strip():
        return False
    for name in re.findall(r"[A-Za-z_][A-Za-z0-9_']*", strip_comments(script)):
        if "_" in name and name not in local:
            return False
    return all(n in local.values() for n in NEEDS.get(stmt, []))
