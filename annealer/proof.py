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
    CLOSE,
    OPEN,
    Binder,
    _skip_block_comment,
    _skip_string,
    find_top_level,
    indent_of,
    match_bracket,
    mentions,
    normalize_ws,
    parse_binders,
    reindent,
    strip_comments,
)

KW_RE = re.compile(r"(?P<kw>theorem|lemma|def|abbrev|instance|example|structure|inductive|class)\b")
MOD_RE = re.compile(r"(?:private|protected|noncomputable|partial|unsafe|scoped|local|nonrec)\b")
# Note: `set_option ... in` is intentionally left as a non-theorem chunk so `Config.forbidden`
# (`set_option`) never flags pre-existing file-level options inside `Decl.prefix`.
IN_CMD_LINE_RE = re.compile(
    r"^(?:open|omit|include|attribute|(?:local|scoped)\s+(?:attribute|instance|notation|syntax|macro))\b.*\bin\s*$"
)
DECL_START_AFTER_PREFIX_RE = re.compile(
    r"^[ \t]*(?:/--|@\[|(?:open|omit|include|attribute)\b.*\bin\s*$|"
    r"(?:(?:private|protected|noncomputable|partial|unsafe|scoped|local|nonrec)\s+)*"
    r"(?:theorem|lemma|def|abbrev|instance|example|structure|inductive|class)\b)"
)
MUTABLE_KW = {"theorem", "lemma"}
INDENTED_DECL_RE = re.compile(
    r"^[ \t]+(?:(?:private|protected|noncomputable|partial|unsafe|scoped|local|nonrec)\s+)*"
    r"(?:theorem|lemma|def|abbrev|instance|example|structure|inductive|class)\b"
)


def _update_block_depth(line: str, depth: int) -> int:
    """Advance nested `/- ... -/` block comment depth across a single line."""
    i = 0
    n = len(line)
    while i < n:
        if depth > 0:
            if line[i : i + 2] == "/-":
                depth += 1
                i += 2
            elif line[i : i + 2] == "-/":
                depth -= 1
                i += 2
            else:
                i += 1
        else:
            if line[i] == '"':
                i = _skip_string(line, i)
            elif line[i : i + 2] == "--":
                break
            elif line[i : i + 2] == "/-":
                depth += 1
                i += 2
            else:
                i += 1
    return depth


def _consume_prefix_tokens(seg: str, allow_modifiers: bool) -> int:
    """Consume leading comments, docstrings, `@[...]` attributes, `... in` commands,
    and (if allow_modifiers) declaration modifiers. Returns index reached."""
    i = 0
    n = len(seg)
    while i < n:
        if seg[i].isspace():
            i += 1
            continue
        if seg[i : i + 2] == "--":
            nl = seg.find("\n", i + 2)
            i = n if nl < 0 else nl + 1
            continue
        if seg[i : i + 2] == "/-":
            i = _skip_block_comment(seg, i)
            continue
        if seg[i : i + 2] == "@[":
            try:
                close = match_bracket(seg, i + 1)
                i = close + 1
                continue
            except ValueError:
                break
        line_end = seg.find("\n", i)
        raw_line = seg[i:] if line_end < 0 else seg[i:line_end]
        clean_line = strip_comments(raw_line).strip()
        if IN_CMD_LINE_RE.match(clean_line):
            i = n if line_end < 0 else line_end + 1
            continue
        if allow_modifiers:
            m = MOD_RE.match(seg, i)
            if m and (m.end() == n or seg[m.end()].isspace()):
                i = m.end()
                continue
        break
    return i


def _is_standalone_decl_prefix(seg: str) -> bool:
    """True if `seg` consists solely of docstrings, `@[...]` attributes, or `<cmd> ... in` lines."""
    st = seg.strip()
    if not st:
        return False
    end = _consume_prefix_tokens(st, allow_modifiers=False)
    if end != len(st):
        return False
    if "/--" in st or "@[" in st:
        return True
    for ln in strip_comments(st).splitlines():
        if IN_CMD_LINE_RE.match(ln.strip()):
            return True
    return False


def _find_eqn_compiler_split(rest: str) -> int:
    """Return index of the `\n` immediately preceding the first top-level equation-compiler
    clause (`\n  | pat => ...`) at bracket depth 0 outside `match ... with`, or -1 if none.

    Stops scanning if a top-level `:=` is encountered first (standard `:=` declaration).
    """
    depth = 0
    match_depth = 0
    i = 0
    n = len(rest)
    last_nl = -1
    at_line_start = False
    while i < n:
        if rest[i] == '"':
            i = _skip_string(rest, i)
            at_line_start = False
            continue
        if rest[i : i + 2] == "--":
            nl = rest.find("\n", i + 2)
            if nl < 0:
                break
            last_nl = nl
            i = nl + 1
            at_line_start = True
            continue
        if rest[i : i + 2] == "/-":
            end = _skip_block_comment(rest, i)
            sub = rest[i:end]
            if "\n" in sub:
                last_nl = i + sub.rfind("\n")
                at_line_start = True
            else:
                at_line_start = False
            i = end
            continue
        c = rest[i]
        if c == "\n":
            last_nl = i
            at_line_start = True
            i += 1
            continue
        if c in " \t\r":
            i += 1
            continue
        if depth == 0 and rest.startswith(":=", i):
            return -1
        if c in OPEN:
            depth += 1
            at_line_start = False
            i += 1
            continue
        if c in CLOSE:
            depth = max(0, depth - 1)
            at_line_start = False
            i += 1
            continue
        if depth == 0:
            if (
                at_line_start
                and c == "|"
                and i + 1 < n
                and rest[i + 1] in " \t"
                and match_depth == 0
                and last_nl >= 0
            ):
                # Confirm this `| pat =>` arm actually has a top-level `=>` before any `:=`
                arrow = find_top_level(rest, "=>", i + 1)
                colon_eq = find_top_level(rest, ":=", i + 1)
                if arrow >= 0 and (colon_eq < 0 or arrow < colon_eq):
                    return last_nl
            if i == 0 or not (rest[i - 1].isalnum() or rest[i - 1] in "_'"):
                km = re.match(r"[A-Za-z_][A-Za-z0-9_']*", rest[i:])
                if km:
                    if km.group(0) == "match":
                        match_depth += 1
                    i += len(km.group(0))
                    at_line_start = False
                    continue
        at_line_start = False
        i += 1
    return -1


def _has_top_level_where(body: str) -> bool:
    """True if `body` contains a top-level `where` auxiliary definition block."""
    clean = strip_comments(body)
    depth = 0
    i = 0
    n = len(clean)
    at_line_start = False
    while i < n:
        c = clean[i]
        if c == '"':
            i = _skip_string(clean, i)
            at_line_start = False
            continue
        if c == "\n":
            at_line_start = True
            i += 1
            continue
        if c in " \t\r":
            i += 1
            continue
        if c in OPEN:
            depth += 1
        elif c in CLOSE:
            depth = max(0, depth - 1)
        elif depth == 0 and at_line_start:
            if clean.startswith("where", i) and (i + 5 == n or not (clean[i + 5].isalnum() or clean[i + 5] in "_'")):
                return True
        at_line_start = False
        i += 1
    return False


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
        if self.type:
            return f"have{n}{b} : {self.type}"
        return f"have{n}{b}"


@dataclass
class Decl:
    prefix: str           # doc comment / attributes / `... in` commands / modifiers
    keyword: str
    name: str
    signature: str        # raw text between name and ':=' (or before first eqn-compiler arm)
    body: str             # raw text after ':=' (or eqn-compiler arms) with trailing ws stripped
    trail: str = "\n\n"   # trailing whitespace
    gap: str = " "        # whitespace between keyword and name
    assign_sep: str = ":="  # ":=" for standard decls, "" for equation-compiler pattern-matching decls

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

    def is_private(self) -> bool:
        """True if the declaration modifiers include `private` (comments/docs ignored)."""
        return bool(re.search(r"\bprivate\b", strip_comments(self.prefix)))

    def is_tactic(self) -> bool:
        if self.assign_sep != ":=":
            return False
        if _has_top_level_where(self.body):
            return False
        return strip_comments(self.body).lstrip().startswith("by") and self.body.lstrip().startswith("by")

    def tactic_lines(self) -> list[str] | None:
        """Body as a list of absolute-indented tactic lines (normalized)."""
        if not self.is_tactic():
            return None
        return proof_to_lines(self.body.strip(), 2)

    def set_tactic_lines(self, lines: list[str]) -> None:
        if not self.assign_sep:
            if not self.signature.endswith((" ", "\n", "\t")):
                self.signature += " "
            self.assign_sep = ":="
        self.body = " by\n" + "\n".join(lines)

    def set_body(self, text_after_assign: str) -> None:
        if not self.assign_sep:
            if not self.signature.endswith((" ", "\n", "\t")):
                self.signature += " "
            self.assign_sep = ":="
        self.body = text_after_assign.rstrip()

    def render(self) -> str:
        return f"{self.prefix}{self.keyword}{self.gap}{self.name}{self.signature}{self.assign_sep}{self.body}{self.trail}"

    def text(self) -> str:
        return self.render()


def proof_to_lines(proof: str, indent: int) -> list[str]:
    """`by tac` / `by\n  tac\n  tac` -> tactic lines at `indent`."""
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
    anonymous = (not left) or left.startswith(":")
    if anonymous:
        name, rest = "this", left
        binders = []
    else:
        m = re.match(r"(«[^»]+»|[^\s(\[{⦃:⟨]+)", left)
        if not m:
            return None
        name = m.group(1)
        try:
            binders, rest = parse_binders(left[m.end():])
        except ValueError:
            return None
        rest = rest.strip()
    if not rest:
        # Untyped `have h := rhs` / `have := rhs`.
        return Have(start, end, base, name, anonymous, binders, "", proof)
    if not rest.startswith(":"):
        return None
    return Have(start, end, base, name, anonymous, binders, rest[1:].strip(), proof)


@dataclass
class TacticStep:
    start: int            # start line index within block_lines
    end: int              # one past last line index within block_lines
    indent: int
    text: str             # joined raw lines[start:end]


@dataclass
class AnyHave:
    start: int
    end: int
    indent: int
    name: str             # "this" if anonymous
    anonymous: bool
    binders: list[Binder]
    type: str | None      # None for untyped `have h := rhs`
    proof: str            # raw rhs after ':='


@dataclass
class TacticBlock:
    path: str
    lines: list[str]
    replace: object       # Callable[[list[str]], list[str]] returning updated root lines


BULLET_LINE_RE = re.compile(r"^(\s*)(·)\s+(.*)$")
ARM_HEADER_RE = re.compile(r"^(\s*)(?:\|\s+.*=>|case\s+.*=>)\s*$")


def parse_tactic_steps(lines: list[str]) -> list[TacticStep]:
    """Partition a tactic block into top-level logical steps at its base indent."""
    nonblank = [l for l in lines if l.strip()]
    if not nonblank:
        return []
    base = min(indent_of(l) for l in nonblank)
    steps: list[TacticStep] = []
    i = 0
    n = len(lines)
    while i < n:
        if not lines[i].strip():
            i += 1
            continue
        if indent_of(lines[i]) == base:
            j = i + 1
            has_with = strip_comments(lines[i]).rstrip().endswith("with")
            while j < n and (
                not lines[j].strip()
                or indent_of(lines[j]) > base
                or (has_with and indent_of(lines[j]) == base and lines[j].lstrip().startswith("| "))
            ):
                j += 1
            while j > i + 1 and not lines[j - 1].strip():
                j -= 1
            steps.append(TacticStep(i, j, base, "\n".join(lines[i:j])))
            i = j
        else:
            i += 1
    return steps


def parse_any_have(step: TacticStep) -> AnyHave | None:
    """Parse either a typed `have h : T := rhs` or untyped `have h := rhs` step."""
    st = step.text.lstrip()
    if not re.match(r"have\b", st):
        return None
    s = st[len("have"):]
    assign = find_top_level(s, ":=")
    if assign < 0:
        return None
    left, proof = s[:assign].strip(), s[assign + 2 :]
    if not left:
        return AnyHave(step.start, step.end, step.indent, "this", True, [], None, proof)
    if left.startswith(":"):
        return AnyHave(step.start, step.end, step.indent, "this", True, [], left[1:].strip(), proof)
    m = re.match(r"(«[^»]+»|[^\s(\[{⦃:⟨]+)", left)
    if not m:
        return None
    name = m.group(1)
    rest_after = left[m.end():].strip()
    if not rest_after:
        return AnyHave(step.start, step.end, step.indent, name, False, [], None, proof)
    try:
        binders, rest = parse_binders(left[m.end():])
    except ValueError:
        return None
    rest = rest.strip()
    if not rest:
        return AnyHave(step.start, step.end, step.indent, name, False, binders, None, proof)
    if rest.startswith(":"):
        return AnyHave(step.start, step.end, step.indent, name, False, binders, rest[1:].strip(), proof)
    return None


def iter_tactic_blocks(root_lines: list[str], max_blocks: int = 64) -> list[TacticBlock]:
    """Yield the root tactic block plus nested `·` bullet branches, `| pat =>` / `case` arms,
    and multi-line `have ... := by` subblocks, each with a pure `replace(new_sub_lines)` closure."""
    out: list[TacticBlock] = []

    def visit(cur_lines: list[str], path: str, apply_to_root) -> None:
        if len(out) >= max_blocks:
            return
        nonblank = [l for l in cur_lines if l.strip()]
        if not nonblank:
            return
        out.append(TacticBlock(path, cur_lines, apply_to_root))
        base = min(indent_of(l) for l in nonblank)
        n = len(cur_lines)
        i = 0
        b_idx = 0
        while i < n and len(out) < max_blocks:
            line = cur_lines[i]
            if not line.strip():
                i += 1
                continue
            bm = BULLET_LINE_RE.match(line)
            if bm and len(bm.group(1)) == base:
                lead_ws, _dot, first_rest = bm.group(1), bm.group(2), bm.group(3)
                j = i + 1
                while j < n and (not cur_lines[j].strip() or indent_of(cur_lines[j]) > base):
                    j += 1
                while j > i + 1 and not cur_lines[j - 1].strip():
                    j -= 1
                inner_pad = lead_ws + "  "
                if first_rest.strip():
                    sub_lines = [inner_pad + first_rest] + list(cur_lines[i + 1 : j])
                else:
                    sub_lines = list(cur_lines[i + 1 : j])

                def make_bullet_replacer(s_i=i, s_j=j, l_ws=lead_ws, i_pad=inner_pad):
                    def _rep(new_sub: list[str]) -> list[str]:
                        cleaned = [l for l in new_sub if l.strip()]
                        if not cleaned:
                            return cur_lines
                        first = cleaned[0]
                        if first.startswith(i_pad):
                            bullet_first = l_ws + "· " + first[len(i_pad):]
                        else:
                            bullet_first = l_ws + "· " + first.lstrip()
                        rebuilt = list(cur_lines[:s_i]) + [bullet_first] + cleaned[1:] + list(cur_lines[s_j:])
                        return apply_to_root(rebuilt)
                    return _rep

                if sub_lines:
                    visit(sub_lines, f"{path}.b{b_idx}", make_bullet_replacer())
                    b_idx += 1
                i = j
                continue

            am = ARM_HEADER_RE.match(strip_comments(line).rstrip())
            if am and indent_of(line) == base:
                j = i + 1
                while j < n and (not cur_lines[j].strip() or indent_of(cur_lines[j]) > base):
                    j += 1
                while j > i + 1 and not cur_lines[j - 1].strip():
                    j -= 1
                sub_lines = list(cur_lines[i + 1 : j])
                if any(l.strip() for l in sub_lines):
                    def make_arm_replacer(s_i=i, s_j=j):
                        def _rep(new_sub: list[str]) -> list[str]:
                            cleaned = [l for l in new_sub if l.strip()]
                            if not cleaned:
                                return cur_lines
                            rebuilt = list(cur_lines[: s_i + 1]) + cleaned + list(cur_lines[s_j:])
                            return apply_to_root(rebuilt)
                        return _rep
                    visit(sub_lines, f"{path}.a{b_idx}", make_arm_replacer())
                    b_idx += 1
                i = j
                continue

            i += 1

    visit(root_lines, "root", lambda x: x)
    return out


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
        starts: list[int] = []
        block_depth = 0
        after_in_cmd = False
        for i, line in enumerate(lines):
            stripped = line.strip()
            if block_depth == 0 and stripped:
                if (
                    indent_of(line) == 0
                    or INDENTED_DECL_RE.match(line)
                    or (after_in_cmd and DECL_START_AFTER_PREFIX_RE.match(line))
                ):
                    starts.append(i)
                clean_ln = strip_comments(line).strip()
                after_in_cmd = bool(IN_CMD_LINE_RE.match(clean_ln))
            elif block_depth == 0 and not stripped:
                after_in_cmd = False
            block_depth = _update_block_depth(line, block_depth)
        if not starts or starts[0] != 0:
            starts.insert(0, 0)
        raw_segs: list[str] = []
        for k, s in enumerate(starts):
            e = starts[k + 1] if k + 1 < len(starts) else len(lines)
            seg = "\n".join(lines[s:e])
            if k + 1 < len(starts):
                seg += "\n"
            raw_segs.append(seg)
        segs: list[str] = []
        for seg in raw_segs:
            if segs and re.match(r"where\b", seg.lstrip()):
                segs[-1] += seg
            else:
                segs.append(seg)
        merged: list[str] = []
        carry = ""
        for seg in segs:
            st = seg.strip()
            if _is_standalone_decl_prefix(seg) or (carry and st.startswith("--") and "\n" not in st):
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
        pos = _consume_prefix_tokens(seg, allow_modifiers=True)
        m = KW_RE.match(seg, pos)
        if not m:
            return None
        kw = m.group("kw")
        if kw not in MUTABLE_KW:
            return None
        prefix = seg[: m.start("kw")]
        after_kw = seg[m.end("kw") :]
        nm = re.match(r"\s+((?:«[^»]+»|[^\s(\[{⦃:]+))", after_kw)
        if not nm:
            return None
        raw_name = nm.group(1)
        if raw_name.endswith(".") and after_kw[nm.end():].startswith("{"):
            name = raw_name[:-1]
            name_end = nm.end() - 1
            if not name or after_kw.find("}", name_end + 2) < 0:
                return None
        elif ".{" in raw_name:
            dot_idx = raw_name.index(".{")
            name = raw_name[:dot_idx]
            name_end = nm.start(1) + dot_idx
            if not name or after_kw.find("}", name_end + 2) < 0:
                return None
        else:
            name = raw_name
            name_end = nm.end()
        rest = after_kw[name_end:]
        eqn_split = _find_eqn_compiler_split(rest)
        if eqn_split >= 0:
            signature = rest[:eqn_split]
            body_raw = rest[eqn_split:]
            body = body_raw.rstrip()
            trail = body_raw[len(body):]
            return Decl(prefix, kw, name, signature, body, trail, gap=after_kw[: nm.start(1)], assign_sep="")
        assign = find_top_level(rest, ":=")
        if assign < 0:
            return None
        signature = rest[:assign]
        body_raw = rest[assign + 2 :]
        body = body_raw.rstrip()
        trail = body_raw[len(body):]
        return Decl(prefix, kw, name, signature, body, trail, gap=after_kw[: nm.start(1)], assign_sep=":=")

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

    def _decl_ident_set(self, d: Decl) -> frozenset[str]:
        cache_key = (d.signature, d.body)
        cached = getattr(d, '_ident_cache', None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        clean = strip_comments(d.signature + ' ' + d.body)
        iset = frozenset(re.findall(r"«[^»]+»|[A-Za-z_][A-Za-z0-9_']*", clean))
        object.__setattr__(d, '_ident_cache', (cache_key, iset))
        return iset

    def users(self, name: str) -> list[Decl]:
        out: list[Decl] = []
        for d in self.decls():
            if d.name != name and name in self._decl_ident_set(d) and mentions(d.signature + d.body, name):
                out.append(d)
        return out

    def mentioned_anywhere(self, name: str, exclude: str | None = None) -> bool:
        for c in self.chunks:
            if isinstance(c, Decl):
                if c.name in (name, exclude):
                    continue
                if name in self._decl_ident_set(c) and mentions(c.signature + c.body, name):
                    return True
            elif name in c and mentions(c, name):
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
