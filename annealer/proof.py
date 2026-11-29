"""A Lean file as a list of chunks, some of which are mutable theorems.

Round-trip guarantee: `LeanFile.parse(src).render() == src` for any input.
Mutations only ever touch theorem/lemma chunks; everything else (imports,
defs, namespaces, comments) is carried through byte-for-byte.
"""
from __future__ import annotations

import copy
import hashlib
import re
from dataclasses import dataclass, field

from .syntax import (
    Binder,
    find_top_level,
    indent_of,
    mentions,
    normalize_ws,
    parse_binders,
    reindent,
)

DECL_RE = re.compile(
    r"^(?P<prefix>(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|partial|unsafe)\s+)*)"
    r"(?P<kw>theorem|lemma|def|abbrev|instance|example|structure|inductive|class)\b"
)
MUTABLE_KW = {"theorem", "lemma"}


@dataclass
class Have:
    start: int            # first line index within the tactic block
    end: int              # one past last line index
    indent: int
    name: str             # "this" if anonymous
    anonymous: bool
    binders: list[Binder]
    type: str
    proof: str            # raw text after ':=' (may be multi-line, absolute indent)

    @property
    def binder_text(self) -> str:
        return " ".join(b.text for b in self.binders)

    def header(self) -> str:
        b = (" " + self.binder_text) if self.binders else ""
        n = "" if self.anonymous else " " + self.name
        return f"have{n}{b} : {self.type}"


@dataclass
class Decl:
    prefix: str           # doc comment / attributes / modifiers
    keyword: str
    name: str
    signature: str        # raw text between name and ':=' (binders and ': type')
    body: str             # raw text after ':=' with trailing whitespace stripped
    trail: str = "\n\n"   # trailing whitespace
    gap: str = " "        # whitespace between keyword and name

    # ---- derived views -------------------------------------------------
    @property
    def mutable(self) -> bool:
        return self.keyword in MUTABLE_KW

    def binders_and_type(self) -> tuple[list[Binder], str]:
        binders, rest = parse_binders(self.signature)
        rest = rest.strip()
        if rest.startswith(":"):
            rest = rest[1:]
        return binders, rest.strip()

    def statement_key(self) -> str:
        """Whitespace-normalized signature, used for identity of statements."""
        return normalize_ws(self.signature)

    def is_tactic(self) -> bool:
        return self.body.lstrip().startswith("by")

    def tactic_lines(self) -> list[str] | None:
        """Body as a list of absolute-indented tactic lines (normalized)."""
        if not self.is_tactic():
            return None
        return proof_to_lines(self.body.strip(), 2)

    def set_tactic_lines(self, lines: list[str]) -> None:
        self.body = " by\n" + "\n".join(lines)

    def set_body(self, text_after_assign: str) -> None:
        self.body = text_after_assign.rstrip()

    def render(self) -> str:
        return f"{self.prefix}{self.keyword}{self.gap}{self.name}{self.signature}:={self.body}{self.trail}"

    def text(self) -> str:
        return self.render()


def proof_to_lines(proof: str, indent: int) -> list[str]:
    """`by tac` / `by\\n  tac\\n  tac` -> tactic lines at `indent`."""
    proof = proof.strip()
    assert proof.startswith("by")
    after = proof[2:]
    if "\n" in after:
        head, tail = after.split("\n", 1)
    else:
        head, tail = after, ""
    lines: list[str] = []
    if head.strip():
        lines.append(" " * indent + head.strip())
    if tail.strip():
        lines.extend(reindent(tail.rstrip(), indent).split("\n"))
    return lines


def render_proof(proof: str, indent: int) -> str:
    """Render a proof (tactic or term) as text to follow ':='."""
    p = proof.strip()
    if p.startswith("by"):
        lines = proof_to_lines(p, indent)
        if len(lines) == 1:
            return " by " + lines[0].strip()
        return " by\n" + "\n".join(lines)
    if "\n" in p:
        head, tail = p.split("\n", 1)
        return " " + head + "\n" + reindent(tail, indent)
    return " " + p


def parse_haves(lines: list[str]) -> list[Have]:
    """Top-level `have`s in a tactic block (lines at the block's base indent)."""
    nonblank = [l for l in lines if l.strip()]
    if not nonblank:
        return []
    base = min(indent_of(l) for l in nonblank)
    out: list[Have] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip() and indent_of(line) == base and re.match(r"have\b", line.strip()):
            j = i + 1
            while j < len(lines) and (not lines[j].strip() or indent_of(lines[j]) > base):
                j += 1
            # don't swallow trailing blank lines
            while j > i + 1 and not lines[j - 1].strip():
                j -= 1
            h = _parse_have("\n".join(lines[i:j]), i, j, base)
            if h is not None:
                out.append(h)
            i = j
        else:
            i += 1
    return out


def _parse_have(text: str, start: int, end: int, base: int) -> Have | None:
    s = text.strip()[len("have"):]
    assign = find_top_level(s, ":=")
    if assign < 0:
        return None
    left, proof = s[:assign], s[assign + 2 :]
    left = left.strip()
    anonymous = left.startswith(":")
    if anonymous:
        name, rest = "this", left
        binders = []
    else:
        m = re.match(r"([^\s(\[{⦃:]+)", left)
        if not m:
            return None
        name = m.group(1)
        binders, rest = parse_binders(left[m.end():])
        rest = rest.strip()
    if not rest.startswith(":"):
        return None  # `have h := term` with no type: can't extract safely
    return Have(start, end, base, name, anonymous, binders, rest[1:].strip(), proof)


def iter_have_depths(lines: list[str], depth: int = 0):
    """Yield (have, depth) for all haves, recursing into tactic-mode have proofs."""
    for h in parse_haves(lines):
        yield h, depth
        p = h.proof.strip()
        if p.startswith("by"):
            yield from iter_have_depths(proof_to_lines(p, 2), depth + 1)


@dataclass
class LeanFile:
    chunks: list = field(default_factory=list)   # list[str | Decl]

    # ---- parsing -------------------------------------------------------
    @classmethod
    def parse(cls, src: str) -> "LeanFile":
        lines = src.split("\n")
        # segment starts: non-indented, non-blank lines outside block comments
        starts: list[int] = []
        in_block = False
        for i, line in enumerate(lines):
            stripped = line.strip()
            if in_block:
                if "-/" in line:
                    in_block = False
                continue
            if stripped and indent_of(line) == 0:
                starts.append(i)
            if stripped.startswith("/-") and "-/" not in stripped[2:]:
                in_block = True
        if not starts or starts[0] != 0:
            starts.insert(0, 0)
        segs = []
        for k, s in enumerate(starts):
            e = starts[k + 1] if k + 1 < len(starts) else len(lines)
            seg = "\n".join(lines[s:e])
            if k + 1 < len(starts):
                seg += "\n"
            segs.append(seg)
        # merge doc comments / standalone attribute lines into the next segment
        merged: list[str] = []
        carry = ""
        for seg in segs:
            st = seg.strip()
            if st.startswith("/--") or re.fullmatch(r"(@\[[^\]]*\]\s*)+", st):
                carry += seg
                continue
            merged.append(carry + seg)
            carry = ""
        if carry:
            merged.append(carry)
        chunks: list = []
        for seg in merged:
            d = cls._parse_decl(seg)
            chunks.append(d if d is not None else seg)
        return cls(chunks)

    @staticmethod
    def _parse_decl(seg: str) -> Decl | None:
        # find the keyword after any doc comment
        body_start = 0
        doc = re.match(r"\s*/--.*?-/\s*", seg, flags=re.S)
        if doc:
            body_start = doc.end()
        m = DECL_RE.match(seg[body_start:])
        if not m:
            return None
        kw = m.group("kw")
        if kw not in MUTABLE_KW:
            return None
        prefix = seg[: body_start + m.start("kw")]
        after_kw = seg[body_start + m.end("kw") :]
        nm = re.match(r"\s+([^\s(\[{⦃:]+)", after_kw)
        if not nm:
            return None
        name = nm.group(1)
        rest = after_kw[nm.end():]
        assign = find_top_level(rest, ":=")
        if assign < 0:
            return None
        signature = rest[:assign]
        body_raw = rest[assign + 2 :]
        body = body_raw.rstrip()
        trail = body_raw[len(body):]
        return Decl(prefix, kw, name, signature, body, trail, gap=after_kw[: nm.start(1)])

    # ---- queries ---------------------------------------------------------
    def decls(self) -> list[Decl]:
        return [c for c in self.chunks if isinstance(c, Decl)]

    def names(self) -> list[str]:
        return [d.name for d in self.decls()]

    def get(self, name: str) -> Decl | None:
        for d in self.decls():
            if d.name == name:
                return d
        return None

    def index(self, name: str) -> int:
        for i, c in enumerate(self.chunks):
            if isinstance(c, Decl) and c.name == name:
                return i
        raise KeyError(name)

    def users(self, name: str) -> list[Decl]:
        return [d for d in self.decls() if d.name != name and mentions(d.signature + d.body, name)]

    def mentioned_anywhere(self, name: str, exclude: str | None = None) -> bool:
        for c in self.chunks:
            if isinstance(c, Decl):
                if c.name in (name, exclude):
                    continue
                if mentions(c.signature + c.body, name):
                    return True
            elif mentions(c, name):
                return True
        return False

    def fresh_name(self, base: str) -> str:
        taken = set(self.names())
        if base not in taken:
            return base
        k = 2
        while f"{base}_{k}" in taken:
            k += 1
        return f"{base}_{k}"

    # ---- output ----------------------------------------------------------
    def render(self) -> str:
        return "".join(c.render() if isinstance(c, Decl) else c for c in self.chunks)

    def digest(self) -> str:
        return hashlib.sha256(self.render().encode()).hexdigest()[:16]

    def clone(self) -> "LeanFile":
        return copy.deepcopy(self)
