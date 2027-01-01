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

TOKEN_RE = re.compile(r"[A-Za-z_α-ωΑ-Ω][A-Za-z0-9_'.!?α-ω₀-₉]*|\d+|\S")


def tokens(text: str) -> list[str]:
    """Crude tokenizer used for description-length accounting."""
    text = strip_comments(text)
    return TOKEN_RE.findall(text)


def _skip_string(text: str, i: int) -> int:
    """Given text[i] == '"', return index one past closing quote (or len(text))."""
    n = len(text)
    i += 1
    while i < n:
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == '"':
            return i + 1
        i += 1
    return n


def _skip_block_comment(text: str, i: int) -> int:
    """Given text[i:i+2] == '/-', return index one past matching '-/' (nested)."""
    n = len(text)
    depth = 1
    i += 2
    while i < n and depth > 0:
        if text[i : i + 2] == "/-":
            depth += 1
            i += 2
        elif text[i : i + 2] == "-/":
            depth -= 1
            i += 2
        else:
            i += 1
    return i


def strip_strings(text: str) -> str:
    """Replace Lean string literals with spaces, keeping newlines so line structure survives."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == '"':
            j = _skip_string(text, i)
            chunk = text[i:j]
            out.append("".join("\n" if c == "\n" else " " for c in chunk))
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def code_text(text: str) -> str:
    """Source with comments and string literals removed, for identifier scans."""
    return strip_strings(strip_comments(text))


def strip_comments(text: str) -> str:
    """Remove `--` line comments and nested `/- ... -/` block comments, keeping strings and newlines."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == '"':
            j = _skip_string(text, i)
            out.append(text[i:j])
            i = j
        elif text[i : i + 2] == "--":
            j = text.find("\n", i + 2)
            if j < 0:
                break
            out.append("\n")
            i = j + 1
        elif text[i : i + 2] == "/-":
            j = _skip_block_comment(text, i)
            nl_count = text[i:j].count("\n")
            out.append("\n" * nl_count if nl_count else " ")
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def find_top_level(text: str, needle: str, start: int = 0) -> int:
    """Index of first `needle` at bracket depth 0 (outside comments/strings), or -1."""
    depth = 0
    i = start
    n = len(text)
    while i < n:
        if text[i] == '"':
            i = _skip_string(text, i)
            continue
        if text[i : i + 2] == "--":
            j = text.find("\n", i + 2)
            if j < 0:
                return -1
            i = j + 1
            continue
        if text[i : i + 2] == "/-":
            i = _skip_block_comment(text, i)
            continue
        c = text[i]
        if depth == 0 and text.startswith(needle, i):
            return i
        if c in OPEN:
            depth += 1
        elif c in CLOSE:
            depth = max(0, depth - 1)
        i += 1
    return -1


def match_bracket(text: str, i: int) -> int:
    """Given text[i] is an opening bracket, return index of its match (skipping comments/strings)."""
    depth = 0
    j = i
    n = len(text)
    while j < n:
        if j > i:
            if text[j] == '"':
                j = _skip_string(text, j)
                continue
            if text[j : j + 2] == "--":
                nl = text.find("\n", j + 2)
                if nl < 0:
                    break
                j = nl + 1
                continue
            if text[j : j + 2] == "/-":
                j = _skip_block_comment(text, j)
                continue
        if text[j] in OPEN:
            depth += 1
        elif text[j] in CLOSE:
            depth -= 1
            if depth == 0:
                return j
        j += 1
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
    n = len(text)
    while i < n and text[i].isspace():
        i += 1
    if text.startswith(".{", i):
        close = text.find("}", i + 2)
        if close >= 0:
            i = close + 1
    while True:
        while i < n:
            if text[i].isspace():
                i += 1
            elif text[i : i + 2] == "--":
                nl = text.find("\n", i + 2)
                i = n if nl < 0 else nl + 1
            elif text[i : i + 2] == "/-":
                i = _skip_block_comment(text, i)
            else:
                break
        if i >= n or text[i] not in "({[⦃":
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
