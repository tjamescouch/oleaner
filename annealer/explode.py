"""Proof explosion (melting / reheating): inline helpers, split `rw` lists, hoist nested `have`s.

The design notes describe this with a geodesic / Steiner-DAG analogy. That is an analogy only.
"""
from __future__ import annotations

import re

from .checker import Checker
from .moves import Move
from .proof import LeanFile, parse_haves, proof_to_lines
from .scramble import scramble
from .syntax import find_top_level

_RW_MULTI_RE = re.compile(r"^(?P<ind>\s*)(?P<kw>rw|erw)\s*\[(?P<inner>.+)\]\s*(?P<loc>at\s+.+)?$")


def _split_top_commas(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    pairs = {"(": ")", "[": "]", "{": "}", "⟨": "⟩"}
    closers = set(pairs.values())
    for i, ch in enumerate(text):
        if ch in pairs:
            depth += 1
        elif ch in closers and depth > 0:
            depth -= 1
        elif ch == "," and depth == 0:
            seg = text[start:i].strip()
            if seg:
                parts.append(seg)
            start = i + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _accept_if_valid(cand: LeanFile, checker: Checker | None) -> bool:
    if checker is None:
        return True
    return checker.check(cand.render()).ok


def _shatter_rewrites(f: LeanFile, decl_name: str, checker: Checker | None) -> LeanFile:
    cur = f
    d = cur.get(decl_name)
    if d is None or not d.is_tactic():
        return cur
    lines = d.tactic_lines()
    if not lines:
        return cur

    i = 0
    while i < len(lines):
        m = _RW_MULTI_RE.match(lines[i])
        if not m:
            i += 1
            continue
        items = _split_top_commas(m.group("inner"))
        if len(items) <= 1:
            i += 1
            continue
        ind = m.group("ind")
        kw = m.group("kw")
        loc = (" " + m.group("loc").strip()) if m.group("loc") else ""
        expanded = [f"{ind}{kw} [{it}]{loc}" for it in items]
        trial_lines = lines[:i] + expanded + lines[i + 1 :]
        cand = cur.clone()
        cand.get(decl_name).set_tactic_lines(trial_lines)
        if _accept_if_valid(cand, checker):
            cur = cand
            lines = trial_lines
            i += len(expanded)
        else:
            i += 1
    return cur


def _hoist_nested_haves(f: LeanFile, decl_name: str, checker: Checker | None) -> LeanFile:
    cur = f
    changed = True
    while changed:
        changed = False
        d = cur.get(decl_name)
        if d is None or not d.is_tactic():
            break
        lines = d.tactic_lines()
        if not lines:
            break
        outer_haves = parse_haves(lines)
        for oh in outer_haves:
            p = oh.proof.strip()
            if not p.startswith("by") or oh.binders:
                continue
            inner_lines = proof_to_lines(p, oh.indent + 2)
            inner_haves = parse_haves(inner_lines)
            if not inner_haves:
                continue
            ih = inner_haves[0]
            if ih.anonymous or ih.binders:
                continue
            if any(x.name == ih.name for x in outer_haves):
                continue
            hoisted_line_head = " " * oh.indent + ih.header() + " :="
            hoisted_proof_lines = (
                [hoisted_line_head + " " + ih.proof.strip()]
                if "\n" not in ih.proof.strip()
                else [hoisted_line_head + " " + ih.proof.strip().splitlines()[0]]
                + [" " * (oh.indent + 2) + ln.strip() for ln in ih.proof.strip().splitlines()[1:]]
            )
            rem_inner = inner_lines[: ih.start] + inner_lines[ih.end :]
            if not [ln for ln in rem_inner if ln.strip()]:
                continue
            rebuilt_outer = [" " * oh.indent + oh.header() + " := by"] + rem_inner
            trial_lines = lines[: oh.start] + hoisted_proof_lines + rebuilt_outer + lines[oh.end :]
            cand = cur.clone()
            cand.get(decl_name).set_tactic_lines(trial_lines)
            if _accept_if_valid(cand, checker):
                cur = cand
                changed = True
                break
    return cur


def explode(f: LeanFile, target: str, checker: Checker | None = None, verbose=lambda *_: None) -> LeanFile:
    cur = scramble(f, target, checker=checker, verbose=verbose)
    pruned = True
    while pruned:
        pruned = False
        for d in cur.decls():
            if not d.mutable or d.name == target or cur.users(d.name):
                continue
            res = Move("delete_decl", d.name).apply(cur)
            if res is None:
                continue
            cand, _ = res
            if _accept_if_valid(cand, checker):
                verbose(f"  pruned dead helper {d.name}")
                cur = cand
                pruned = True
                break
    cur = _shatter_rewrites(cur, target, checker)
    cur = _hoist_nested_haves(cur, target, checker)
    return cur
