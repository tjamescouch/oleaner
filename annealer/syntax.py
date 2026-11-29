"""Text-level Lean 4 syntax helpers.

Deliberately shallow: we never try to *understand* Lean, only to cut source
into pieces that the kernel can then accept or reject. Every transformation
built on these helpers is validated by actually compiling the result, so a
parse that is slightly wrong produces a rejected move, never an unsound proof.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

OPEN = "([{⦃⟨"
CLOSE = ")]}⦄⟩"
PAIRS = dict(zip(OPEN, CLOSE))

TOKEN_RE = re.compile(r"[A-Za-z_α-ωΑ-Ω][A-Za-z0-9_'.!?α-ω₀-₉]*|\d+|\S")


def tokens(text: str) -> list[str]:
    """Crude tokenizer used for description-length accounting."""
    text = strip_comments(text)
    return TOKEN_RE.findall(text)


def strip_comments(text: str) -> str:
    # block comments (non-nested is fine for our purposes) then line comments
    text = re.sub(r"/-.*?-/", " ", text, flags=re.S)
    text = re.sub(r"--[^\n]*", "", text)
    return text


def find_top_level(text: str, needle: str, start: int = 0) -> int:
    """Index of first `needle` at bracket depth 0, or -1."""
    depth = 0
    i = start
    n = len(needle)
    while i < len(text):
        c = text[i]
        if c in OPEN:
            depth += 1
        elif c in CLOSE:
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(needle, i):
            return i
        i += 1
    return -1


def match_bracket(text: str, i: int) -> int:
    """Given text[i] is an opening bracket, return index of its match."""
    depth = 0
    for j in range(i, len(text)):
        if text[j] in OPEN:
            depth += 1
        elif text[j] in CLOSE:
            depth -= 1
            if depth == 0:
                return j
    raise ValueError(f"unbalanced bracket at {i}")


@dataclass
class Binder:
    text: str          # e.g. "(xs ys : List Nat)"
    kind: str          # one of ( { [ ⦃
    names: list[str]   # names introduced ([] for anonymous instance)


def parse_binders(text: str) -> tuple[list[Binder], str]:
    """Split leading bracketed binders off `text`. Returns (binders, rest)."""
    binders: list[Binder] = []
    i = 0
    while True:
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text) or text[i] not in "({[⦃":
            break
        j = match_bracket(text, i)
        inner = text[i + 1 : j]
        colon = find_top_level(inner, ":")
        if colon >= 0:
            names = inner[:colon].split()
        elif text[i] == "[":
            names = []
        else:
            names = inner.split()
        binders.append(Binder(text[i : j + 1], text[i], names))
        i = j + 1
    return binders, text[i:]


def binders_to_forall(binders: list[Binder], body: str) -> str:
    if not binders:
        return body.strip()
    return "∀ " + " ".join(b.text for b in binders) + ", " + body.strip()


def split_forall(stmt: str) -> tuple[list[Binder], str] | None:
    """`∀ (a : A) {b : B}, P` -> ([binders], "P"). None if not bracketed-∀."""
    s = stmt.strip()
    if not s.startswith("∀"):
        return None
    rest = s[1:]
    binders, after = parse_binders(rest)
    after = after.lstrip()
    if not binders or not after.startswith(","):
        return None
    return binders, after[1:].strip()


def indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def reindent(block: str, new_indent: int) -> str:
    """Shift a multi-line block so its minimum indentation is `new_indent`."""
    lines = block.split("\n")
    nonblank = [l for l in lines if l.strip()]
    if not nonblank:
        return block
    base = min(indent_of(l) for l in nonblank)
    out = []
    for l in lines:
        if not l.strip():
            out.append("")
        else:
            out.append(" " * new_indent + l[base:])
    return "\n".join(out)


def ident_re(name: str) -> re.Pattern:
    """Match `name` as a whole Lean identifier (not as part of a.b or ab')."""
    return re.compile(r"(?<![A-Za-z0-9_'.])" + re.escape(name) + r"(?![A-Za-z0-9_'])")


def mentions(text: str, name: str) -> bool:
    return bool(ident_re(name).search(strip_comments(text)))


def rename(text: str, old: str, new: str) -> str:
    return ident_re(old).sub(new, text)


def normalize_ws(text: str) -> str:
    return " ".join(strip_comments(text).split())
