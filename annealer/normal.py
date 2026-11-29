"""Statement shapes modulo variable renaming and commutativity/associativity of + and *.

`shape("2 * (a * b) ≤ a ^ 2 + b ^ 2", vars)` and
`shape("c * a * 2 ≤ c ^ 2 + a ^ 2", vars)` give the same key, plus the
variable order that maps each statement onto the key. Used by `generalize`
to group instances that a prover wrote in different term orders.

The parser covers arithmetic and relations; anything it doesn't understand
(function application, binders, set notation...) is kept as an opaque,
order-sensitive node, so unusual statements degrade to syntactic matching
rather than to wrong matches. Wrong groupings are possible in principle and
are caught by the kernel: the bridge proof at each instance must check.
"""
from __future__ import annotations

from .syntax import tokens

REL = {"≤", "<", "=", "≥", ">", "≠", "↔", "∧", "∨", "→"}
ADD = {"+", "-"}
MUL = {"*", "/"}
COMM = {"+", "*", "=", "≠", "∧", "∨", "↔"}


class Node:
    __slots__ = ("op", "kids", "leaf")

    def __init__(self, op=None, kids=None, leaf=None):
        self.op, self.kids, self.leaf = op, kids or [], leaf


class _P:
    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self):
        tok = self.t[self.i]
        self.i += 1
        return tok

    def rel(self):
        left = self.add()
        while self.peek() in REL:
            op = self.take()
            right = self.add()
            left = Node(op, [left, right])
        return left

    def add(self):
        left = self.mul()
        while self.peek() in ADD:
            op = self.take()
            right = self.mul()
            left = Node(op, [left, right])
        return left

    def mul(self):
        left = self.pow()
        while self.peek() in MUL:
            op = self.take()
            right = self.pow()
            left = Node(op, [left, right])
        return left

    def pow(self):
        base = self.unary()
        if self.peek() == "^":
            self.take()
            return Node("^", [base, self.pow()])
        return base

    def unary(self):
        if self.peek() == "-":
            self.take()
            return Node("neg", [self.unary()])
        return self.app()

    def app(self):
        head = self.atom()
        args = []
        while self.peek() is not None and (self.peek() == "(" or _is_atom(self.peek())):
            args.append(self.atom())
        return Node("app", [head] + args) if args else head

    def atom(self):
        tok = self.peek()
        if tok is None:
            raise ValueError("eof")
        if tok == "(":
            self.take()
            e = self.rel()
            if self.take() != ")":
                raise ValueError("paren")
            return e
        if not _is_atom(tok):
            raise ValueError(f"unexpected {tok}")
        self.take()
        return Node(leaf=tok)


def _is_atom(tok: str) -> bool:
    return tok[0].isalnum() or tok[0] == "_" or tok[0] in "ℝℕℤℚℂ" or ord(tok[0]) > 0x370 and tok not in REL | ADD | MUL | {"^", "¬"}


def parse(text: str) -> Node | None:
    p = _P(tokens(text))
    try:
        e = p.rel()
    except (ValueError, IndexError):
        return None
    return e if p.i == len(p.t) else None


def _flatten(n: Node) -> Node:
    if n.leaf is not None:
        return n
    kids = [_flatten(k) for k in n.kids]
    if n.op in ("+", "*"):
        flat = []
        for k in kids:
            flat.extend(k.kids if k.op == n.op else [k])
        kids = flat
    return Node(n.op, kids)


def _render(n: Node, name) -> str:
    if n.leaf is not None:
        return name(n.leaf)
    k = [_render(c, name) for c in n.kids]
    if n.op == "neg":
        return f"(-{k[0]})"
    if n.op == "app":
        return "(" + " ".join(k) + ")"
    return "(" + f" {n.op} ".join(k) + ")"


def _sort(n: Node, key) -> Node:
    if n.leaf is not None:
        return n
    kids = [_sort(k, key) for k in n.kids]
    if n.op in COMM:
        kids = sorted(kids, key=key)
    return Node(n.op, kids)


def _first_order(n: Node, vars_) -> list[str]:
    out: list[str] = []

    def go(m):
        if m.leaf is not None:
            if m.leaf in vars_ and m.leaf not in out:
                out.append(m.leaf)
        else:
            for k in m.kids:
                go(k)
    go(n)
    return out


def shape(text: str, vars_) -> tuple[str, list[str]] | None:
    """(key, variable order) or None if the text mentions no variables / won't parse."""
    tree = parse(text)
    if tree is None:
        return None
    tree = _flatten(tree)
    # pass 1: sort with all variables anonymous, so names don't drive the order
    anon = lambda m: _render(m, lambda x: "V" if x in vars_ else x)
    tree = _sort(tree, anon)
    order = _first_order(tree, vars_)
    # passes 2-3: break ties using placeholder positions, until stable
    for _ in range(3):
        idx = {v: i for i, v in enumerate(order)}
        tree = _sort(tree, lambda m: _render(m, lambda x: f"#{idx[x]}" if x in idx else x))
        new = _first_order(tree, vars_)
        if new == order:
            break
        order = new
    if not order:
        return None
    idx = {v: i for i, v in enumerate(order)}
    return _render(tree, lambda x: f"#{idx[x]}" if x in idx else x), order
