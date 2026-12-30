"""Macro-moves: composite transformations meant to map valid proofs to valid proofs.

The Rubik's-cube idea: instead of arbitrary text edits (which almost always
break the proof), each move is a structured transformation that *should*
preserve validity -- extract a `have` into a lemma, inline a lemma as a
`have`, replace a step with an automation call, merge duplicate lemmas.
"Should" because these work on text; the Lean kernel has the final word and
any move it rejects is simply discarded.

Every move returns (new_file, touched_names) or None if not applicable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .proof import Decl, Have, LeanFile, parse_haves, render_proof
from .normal import shape
from .syntax import mentions, normalize_ws, reindent, rename, split_forall, tokens


@dataclass
class Move:
    kind: str
    target: str                       # decl the move is "about" (for freezing stats)
    args: dict = field(default_factory=dict)

    def describe(self) -> str:
        a = ",".join(f"{k}={v}" for k, v in sorted(self.args.items()) if k != "text")
        return f"{self.kind}({self.target}{',' if a else ''}{a})"

    def apply(self, f: LeanFile):
        fn = APPLY[self.kind]
        return fn(f.clone(), self)


# ---------------------------------------------------------------------------
# helpers

def _have_text(h: Have, proof_text: str) -> list[str]:
    """Render a have as lines at indent h.indent."""
    pad = " " * h.indent
    rendered = render_proof(proof_text, h.indent + 2)
    return (pad + h.header() + " :=" + rendered).split("\n")


def _ensure_tactic(d: Decl) -> list[str]:
    """Tactic lines for d's body, converting a term proof to `exact`."""
    lines = d.tactic_lines()
    if lines is not None:
        return lines
    term = d.body.strip()
    return ("  exact " + render_proof(term, 4).lstrip()).split("\n")


# ---------------------------------------------------------------------------
# moves

def extract_have(f: LeanFile, mv: Move):
    """Lift a top-level `have` in decl `target` to a theorem placed before it."""
    d = f.get(mv.target)
    if d is None:
        return None
    lines = d.tactic_lines()
    if lines is None:
        return None
    haves = parse_haves(lines)
    k = mv.args["have"]
    if k >= len(haves):
        return None
    h = haves[k]
    fresh = mv.args.get("fresh", False)
    if not fresh and not h.anonymous and h.name not in f.names():
        new_name, keep_alias = h.name, False
    else:
        new_name, keep_alias = f.fresh_name(f"{d.name}_{h.name}"), True
    sig = (" " + h.binder_text if h.binders else "") + " : " + h.type + " "
    new_decl = Decl("", "theorem", new_name, sig, render_proof(h.proof, 2))
    if keep_alias:
        alias = " " * h.indent + ("have := @" if h.anonymous else f"have {h.name} := @") + new_name
        new_lines = lines[: h.start] + [alias] + lines[h.end :]
    else:
        new_lines = lines[: h.start] + lines[h.end :]
    if not any(l.strip() for l in new_lines):
        return None
    d.set_tactic_lines(new_lines)
    f.chunks.insert(f.index(d.name), new_decl)
    return f, {d.name, new_name}


def inline_decl(f: LeanFile, mv: Move):
    """Inline theorem `target` as a `have` at the top of every user; delete it."""
    lem = f.get(mv.target)
    if lem is None or not lem.assign_sep or mv.target == mv.args.get("protected"):
        return None
    users = f.users(lem.name)
    if not users:
        return None
    # don't inline if non-decl chunks (e.g. #check, attribute) mention it
    for c in f.chunks:
        if isinstance(c, str) and mentions(c, lem.name):
            return None
    binders, typ = lem.binders_and_type()
    h = Have(0, 0, 2, lem.name, False, binders, typ, lem.body.strip())
    have_lines = _have_text(h, lem.body.strip())
    touched = set()
    for u in users:
        if mentions(u.signature, lem.name):
            return None  # used in a statement, not a proof
        lines = _ensure_tactic(u)
        u.set_tactic_lines(have_lines + lines)
        touched.add(u.name)
    f.chunks.pop(f.index(lem.name))
    return f, touched


def automate_decl(f: LeanFile, mv: Move):
    d = f.get(mv.target)
    if d is None:
        return None
    new = " by " + mv.args["tactic"]
    if normalize_ws(d.body) == normalize_ws(new):
        return None
    d.set_body(new)
    return f, {d.name}


def automate_have(f: LeanFile, mv: Move):
    d = f.get(mv.target)
    lines = d.tactic_lines() if d else None
    if lines is None:
        return None
    haves = parse_haves(lines)
    k = mv.args["have"]
    if k >= len(haves):
        return None
    h = haves[k]
    if normalize_ws(h.proof) == normalize_ws("by " + mv.args["tactic"]):
        return None
    new_have = _have_text(h, "by " + mv.args["tactic"])
    d.set_tactic_lines(lines[: h.start] + new_have + lines[h.end :])
    return f, {d.name}


def delete_have(f: LeanFile, mv: Move):
    d = f.get(mv.target)
    lines = d.tactic_lines() if d else None
    if lines is None:
        return None
    haves = parse_haves(lines)
    k = mv.args["have"]
    if k >= len(haves):
        return None
    h = haves[k]
    new_lines = lines[: h.start] + lines[h.end :]
    if not any(l.strip() for l in new_lines):
        return None
    d.set_tactic_lines(new_lines)
    return f, {d.name}


def dedup(f: LeanFile, mv: Move):
    """Remove decl `target` whose statement duplicates `keep`; rename references."""
    keep, drop = f.get(mv.args["keep"]), f.get(mv.target)
    if keep is None or drop is None or keep.statement_key() != drop.statement_key():
        return None
    if f.index(keep.name) > f.index(drop.name):
        return None
    f.chunks.pop(f.index(drop.name))
    touched = {keep.name}
    for i, c in enumerate(f.chunks):
        if isinstance(c, Decl):
            if mentions(c.signature + c.body, drop.name):
                c.signature = rename(c.signature, drop.name, keep.name)
                c.body = rename(c.body, drop.name, keep.name)
                touched.add(c.name)
        elif mentions(c, drop.name):
            f.chunks[i] = rename(c, drop.name, keep.name)
    return f, touched


def replace_decl(f: LeanFile, mv: Move):
    """Replace decl `target` with arbitrary new decl text (LLM proposals)."""
    if f.get(mv.target) is None:
        return None
    new = LeanFile.parse(mv.args["text"].strip() + "\n\n")
    new_decls = new.decls()
    if not new_decls:
        return None
    # new decls must not collide with existing names (other than the target)
    existing = set(f.names()) - {mv.target}
    if any(d.name in existing for d in new_decls):
        return None
    for d in new_decls:
        d.trail = "\n\n"
        d.prefix = d.prefix  # attributes allowed; kernel decides
    i = f.index(mv.target)
    f.chunks[i : i + 1] = new_decls
    return f, {d.name for d in new_decls} | {mv.target}


ALIAS_RE = re.compile(r"^(\s*)have(?: (\S+))? := @(\S+)\s*$")


def _aliases(lines: list[str]) -> list[tuple[int, str, str]]:
    """(line index, local name, global name) for `have h := @g` lines."""
    out = []
    for i, l in enumerate(lines):
        m = ALIAS_RE.match(l)
        if m:
            out.append((i, m.group(2) or "this", m.group(3)))
    return out


def unalias(f: LeanFile, mv: Move):
    """Remove `have h := @g`: rename g to h globally if h is free, else rename h to g locally."""
    d = f.get(mv.target)
    lines = d.tactic_lines() if d else None
    if lines is None:
        return None
    al = _aliases(lines)
    k = mv.args["alias"]
    if k >= len(al):
        return None
    i, local, glob = al[k]
    if f.get(glob) is None:
        return None
    rest = lines[:i] + lines[i + 1 :]
    if not any(l.strip() for l in rest):
        return None
    touched = {d.name}
    if local != "this" and local not in f.names():
        if any(isinstance(c, str) and mentions(c, glob) for c in f.chunks):
            return None
        d.set_tactic_lines(rest)
        for c in f.decls():
            if c.name == glob:
                c.name = local
                touched.add(local)
            if mentions(c.signature + c.body, glob):
                c.signature = rename(c.signature, glob, local)
                c.body = rename(c.body, glob, local)
                touched.add(c.name)
        # other decls may now contain `have local := @local`; leave for later moves
    else:
        d.set_tactic_lines([rename(l, local, glob) for l in rest])
    return f, touched


FRESH_VARS = ["x", "y", "z", "w", "u", "v", "p", "q", "r", "s", "t"]
AC_SIMP = "simpa only [mul_comm, mul_assoc, mul_left_comm, add_comm, add_assoc, add_left_comm] using"
INTRO_RE = re.compile(r"^\s*intro\s+(.+?)\s*$")


def _var_types(d: Decl) -> dict[str, tuple[str, str]]:
    """Variables in scope at the top of d's proof: name -> (bracket kind, type).

    Theorem binders whose type mentions no other binder are variables (binders
    like `(ha : 0 ≤ a)` are hypotheses, see `_hyps`). If the statement is
    `∀ a b : T, ...` and the proof starts with `intro`, the intro'd names count too.
    """
    out: dict[str, tuple[str, str]] = {}
    binders, typ = d.binders_and_type()
    for b in binders:
        inner = b.text[1:-1]
        i = inner.find(":")
        if i < 0 or not b.names:
            continue
        t = inner[i + 1 :].strip()
        if any(mentions(t, n) for n in out):
            continue
        for n in b.names:
            out[n] = (b.kind, t)
    lines = d.tactic_lines()
    if lines:
        m = INTRO_RE.match(lines[0])
        if m:
            names = m.group(1).split()
            bound = _forall_names(typ)
            for n, (_orig, t) in zip(names, bound):
                if not any(mentions(t, v) for v in out):
                    out[n] = ("(", t)
    return out


def _forall_names(typ: str) -> list[tuple[str, str]]:
    """`∀ a b : ℝ, P` or `∀ (a : ℝ) (b : ℝ), P` -> [(a, ℝ), (b, ℝ)]."""
    typ = typ.strip()
    m = re.match(r"∀\s+([^,:(\[{]+?)\s*:\s*([^,]+),", typ)
    if m:
        return [(n, m.group(2).strip()) for n in m.group(1).split()]
    sf = split_forall(typ)
    if sf:
        out = []
        for b in sf[0]:
            inner = b.text[1:-1]
            i = inner.find(":")
            if i >= 0:
                out += [(n, inner[i + 1 :].strip()) for n in b.names]
        return out
    return []


def _hyps(d: Decl, lines: list[str], before: int, vars_) -> list[tuple[str, str]]:
    """(name, type) of hypotheses in scope before line `before`: theorem binders
    that mention variables, plus earlier typed top-level `have`s."""
    out = []
    binders, _ = d.binders_and_type()
    for b in binders:
        inner = b.text[1:-1]
        i = inner.find(":")
        if i < 0:
            continue
        t = inner[i + 1 :].strip()
        if any(mentions(t, v) for v in vars_):
            out += [(n, t) for n in b.names]
    for h in parse_haves(lines):
        if h.start < before and not h.binders:
            out.append((h.name, h.type))
    return out


def _canonical(typ: str, vars_: dict) -> tuple[str, list[str]] | None:
    """Statement shape modulo variable renaming and AC of + and * (see normal.py)."""
    sh = shape(typ, vars_)
    if sh is not None:
        return sh
    toks = tokens(typ)       # unparseable: fall back to syntactic shape
    order: list[str] = []
    out = []
    for t in toks:
        if t in vars_:
            if t not in order:
                order.append(t)
            out.append(f"#{order.index(t)}")
        else:
            out.append(t)
    return (" ".join(out), order) if order else None


def _shape_under(typ: str, order: list[str], vars_) -> str | None:
    """Shape of a hypothesis relative to an instance's variable order."""
    sh = shape(typ, vars_)
    if sh is None:
        return None
    key, hord = sh
    if not set(hord) <= set(order):
        return None
    # rename hypothesis placeholders to the instance's numbering
    m = {f"#{i}": f"@{order.index(v)}" for i, v in enumerate(hord)}
    return re.sub(r"#\d+", lambda x: m[x.group(0)], key)


def _subst(text: str, mapping: dict[str, str]) -> str:
    """Simultaneous whole-identifier substitution."""
    if not mapping:
        return text
    pat = re.compile(r"(?<![A-Za-z0-9_'.])(" + "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True))
                     + r")(?![A-Za-z0-9_'])")
    return pat.sub(lambda m: mapping[m.group(1)], text)


def have_groups(d: Decl) -> dict[str, list[int]]:
    """Top-level haves of d grouped by statement shape (modulo variables and AC)."""
    lines = d.tactic_lines()
    if lines is None:
        return {}
    vars_ = _var_types(d)
    groups: dict[str, list[int]] = {}
    for k, h in enumerate(parse_haves(lines)):
        if h.binders:
            continue
        c = _canonical(h.type, vars_)
        if c is None:
            continue
        key = c[0] + " || " + " ".join(vars_[v][1] for v in c[1])
        groups.setdefault(key, []).append(k)
    return groups


def generalize(f: LeanFile, mv: Move):
    """Anti-unify a group of `have`s that have the same shape up to variables and AC.

    The first instance's statement and proof, renamed to fresh variables,
    become a lemma. With args["hyps"], hypotheses whose shape is present at
    every instance (e.g. `0 ≤ #0`, `#0 ≤ #1`) become lemma hypotheses too.
    Each instance becomes `have h := @lemma a b ha`, or, if its statement is
    a different arrangement of the same shape, a bridge:
    `have h : T := by <simpa only [AC lemmas] | linarith [...]> using @lemma ...`.
    The kernel decides whether any of this is right.
    """
    d = f.get(mv.target)
    lines = d.tactic_lines() if d else None
    if lines is None:
        return None
    haves = parse_haves(lines)
    idx = mv.args["haves"]
    if any(k >= len(haves) for k in idx):
        return None
    vars_ = _var_types(d)
    insts = []
    for k in idx:
        c = _canonical(haves[k].type, vars_)
        if c is None:
            return None
        insts.append((haves[k], c[0], c[1]))
    if any(sh != insts[0][1] or len(o) != len(insts[0][2]) for _h, sh, o in insts):
        return None
    first, _, order0 = insts[0]

    # hypotheses common (by shape) to every instance
    hyp_shapes: list[str] = []
    per_inst: list[dict[str, tuple[str, str]]] = []
    if mv.args.get("hyps"):
        for h, _sh, order in insts:
            m: dict[str, tuple[str, str]] = {}
            for name, t in _hyps(d, lines, h.start, vars_):
                s_ = _shape_under(t, order, vars_)
                if s_ is not None and s_ not in m:
                    m[s_] = (name, t)
            per_inst.append(m)
        common = set(per_inst[0])
        for m in per_inst[1:]:
            common &= set(m)
        hyp_shapes = sorted(common)
        if not hyp_shapes:
            return None

    used = set(tokens(first.type + " " + first.proof))
    fresh = [v for v in FRESH_VARS if v not in used and v not in vars_][: len(order0)]
    if len(fresh) < len(order0):
        return None
    vmap = dict(zip(order0, fresh))
    hnames = [f"hyp{i + 1}" for i in range(len(hyp_shapes))]
    hmap = {per_inst[0][s_][0]: hn for s_, hn in zip(hyp_shapes, hnames)} if hyp_shapes else {}

    def br(kind, inner):
        return ("{", "}") if kind == "{" else ("(", ")")
    binders = " ".join(f"{br(vars_[v][0], 0)[0]}{vmap[v]} : {vars_[v][1]}{br(vars_[v][0], 0)[1]}" for v in order0)
    for s_, hn in zip(hyp_shapes, hnames):
        binders += f" ({hn} : {_subst(per_inst[0][s_][1], vmap)})"
    base = first.name if first.name.startswith(d.name + "_") else f"{d.name}_{first.name}"
    name = f.fresh_name(mv.args.get("name") or base)
    lemma_type = _subst(first.type, vmap)
    sig = f" {binders} : {lemma_type} "
    body = render_proof(_subst(first.proof, {**vmap, **hmap}), 2)
    new_decl = Decl("", "theorem", name, sig, body)

    new_lines = list(lines)
    bridge = mv.args.get("bridge", "simpa")
    for j, (h, _sh, order) in sorted(enumerate(insts), key=lambda x: -x[1][0].start):
        args = list(order) + ([per_inst[j][s_][0] for s_ in hyp_shapes] if hyp_shapes else [])
        call = f"@{name} " + " ".join(args)
        inst_type = _subst(lemma_type, dict(zip(fresh, order)))
        lhs = "have" if h.anonymous else f"have {h.name}"
        pad = " " * h.indent
        if normalize_ws(inst_type) == normalize_ws(h.type):
            new_lines[h.start : h.end] = [f"{pad}{lhs} := {call}"]
        elif bridge == "simpa":
            new_lines[h.start : h.end] = [f"{pad}{lhs} : {h.type} := by {AC_SIMP} {call}"]
        else:
            new_lines[h.start : h.end] = [f"{pad}{lhs} : {h.type} := by linarith [{call}]"]
    d.set_tactic_lines(new_lines)
    f.chunks.insert(f.index(d.name), new_decl)
    return f, {d.name, name}


def delete_decl(f: LeanFile, mv: Move):
    """Delete a theorem nothing else mentions (dead after other moves)."""
    if mv.target == mv.args.get("protected") or f.get(mv.target) is None:
        return None
    if f.mentioned_anywhere(mv.target, exclude=mv.target):
        return None
    f.chunks.pop(f.index(mv.target))
    return f, set()


APPLY = {
    "delete_decl": delete_decl,
    "generalize": generalize,
    "unalias": unalias,
    "extract_have": extract_have,
    "inline_decl": inline_decl,
    "automate_decl": automate_decl,
    "automate_have": automate_have,
    "delete_have": delete_have,
    "dedup": dedup,
    "replace_decl": replace_decl,
}


def is_automated(proof: str, tactics: list[str]) -> bool:
    """Already closed by one automation call (or a bare `rfl` term)?

    Swapping one automation tactic for another is a sidegrade that only makes
    the annealer churn, so such proofs get no further automate_* proposals.
    """
    p = normalize_ws(proof)
    if p == "rfl":
        return True
    return p.startswith("by ") and p[3:] in tactics


def enumerate_moves(f: LeanFile, tactics: list[str], frozen: set[str], target: str, protect_public: bool = False, protected_names: set[str] | None = None) -> list[Move]:
    """All rule-based moves applicable to non-frozen decls."""
    moves: list[Move] = []
    decls = f.decls()
    for d in decls:
        if d.name in frozen:
            continue
        if not is_automated(d.body, tactics):
            for t in tactics:
                moves.append(Move("automate_decl", d.name, {"tactic": t}))
        extra_prot = protected_names or set()
        is_prot = (d.name == target) or (d.name in extra_prot) or (protect_public and "private" not in d.prefix.split())
        if not is_prot and f.users(d.name):
            moves.append(Move("inline_decl", d.name, {"protected": target}))
        if not is_prot and not f.mentioned_anywhere(d.name, exclude=d.name):
            moves.append(Move("delete_decl", d.name, {"protected": target}))
        lines = d.tactic_lines()
        if lines is not None:
            for k, h in enumerate(parse_haves(lines)):
                moves.append(Move("extract_have", d.name, {"have": k}))
                moves.append(Move("extract_have", d.name, {"have": k, "fresh": True}))
                moves.append(Move("delete_have", d.name, {"have": k}))
                if not is_automated(h.proof, tactics):
                    for t in tactics:
                        moves.append(Move("automate_have", d.name, {"have": k, "tactic": t}))
            for _key, idx in have_groups(d).items():
                for hyps in (False, True):
                    for bridge in ("simpa", "linarith"):
                        moves.append(Move("generalize", d.name, {"haves": idx, "hyps": hyps, "bridge": bridge}))
            for k, _al in enumerate(_aliases(lines)):
                moves.append(Move("unalias", d.name, {"alias": k}))
    keys: dict[str, str] = {}
    for d in decls:
        key = d.statement_key()
        is_prot_d = (d.name == target) or (d.name in (protected_names or set())) or (protect_public and "private" not in d.prefix.split())
        if key in keys and not is_prot_d and d.name not in frozen:
            moves.append(Move("dedup", d.name, {"keep": keys[key]}))
        keys.setdefault(key, d.name)
    return moves
