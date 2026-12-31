r"""Stage-2 Cross-File Import-DAG Anti-Unification & Cycle-Free LCA Lemma Hoisting.

Thoughtscape (`oLeaner`) multi-file repository compaction engine with Dual-Oracle
differential verification (bitset transitive-reachability DAG vs. independent
brute-force graph-theoretic reference oracle + real Lean 4 kernel & `#print axioms`).

```math
(H^*, \mathcal{C}^*) = \arg\max_{H \in V \cup \{S\}} \left( \sum_{i=1}^k |T_i| - \left(|T_{\mathrm{hoist}}(H)| + \sum_{i=1}^k |T_{\mathrm{call},i}(H)| + \Delta_{\mathrm{import}}(H)\right) \right)
\quad \text{s.t.}\quad \mathrm{acyclic}(G'(H)),\ \forall d \in D(T): \mathrm{def}(d) \preceq_{G'(H)} H,\ \forall C_i: H \preceq_{G'(H)} C_i,\ \mathrm{Kern}(G'(H)) = \mathrm{ok}
```
```sel
best_hoist = @ -(sum_i |T[i]| - (|T_hoist(?H)| + sum_i |T_call(i, ?H)| + delta_import(?H)))
             where acyclic(dag_with(?H)) == 1
               and deps_covered(D_T, ?H) == 1
               and consumers_reach(?H, C) == 1
               and kernel_and_axioms_ok(rewrite(?H)) == 1
```
"""
from __future__ import annotations

import collections
import copy
import hashlib
import lzma
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .config import Config
from .energy import compressed_energy, energy
from .moves import AC_SIMP, FRESH_VARS, _canonical, _hyps, _shape_under, _subst, _var_types
from .normal import Node as NormalNode, parse as parse_normal_expr
from .proof import Decl, Have, LeanFile, iter_tactic_blocks, parse_haves, parse_tactic_steps, render_proof
from .spectral_dag import LEAN_KEYWORDS, LOCAL_BINDER_RE, alpha_normalize_proof_body
from .syntax import (
    Binder,
    ident_re,
    mentions,
    normalize_ws,
    parse_binders,
    rename,
    strip_comments,
    tokens,
)

IMPORT_LINE_RE = re.compile(r"^(?:public\s+|meta\s+)?import\s+(.+)$")
NAMESPACE_CMD_RE = re.compile(
    r"^(?:(noncomputable\s+section|section)(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?"
    r"|namespace\s+([A-Za-z_][A-Za-z0-9_'.]*)"
    r"|end(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?)\s*$"
)
OPEN_CMD_RE = re.compile(r"^open(?:\s+scoped)?\s+(.+)$")
VARIABLE_CMD_RE = re.compile(r"^variable\s+(.+)$")
TOP_SYMBOL_DEF_RE = re.compile(
    r"^(?:(?:private|protected|noncomputable|partial|unsafe|scoped|local|nonrec)\s+)*"
    r"(?P<kw>def|abbrev|structure|inductive|class|opaque|axiom|theorem|lemma)\s+"
    r"(?P<name>«[^»]+»|[A-Za-z_][A-Za-z0-9_']*)"
)
IDENT_SCAN_RE = re.compile(r"«[^»]+»|[A-Za-z_α-ωΑ-Ω][A-Za-z0-9_'.α-ωΑ-Ω₀-₉]*")
AMBIENT_HYP_TACTIC_RE = re.compile(
    r"\b(?:linarith|nlinarith|omega|positivity|simp_all|aesop|assumption|tauto|trivial)\b"
)
AXIOM_DEPENDS_RE = re.compile(r"'([^'\n]+)'\s+depends on axioms:\s*\[([^\]]*)\]")
AXIOM_NONE_RE = re.compile(r"'([^'\n]+)'\s+does not depend on any axioms")


class ImportCycleError(ValueError):
    """Raised when an import graph contains a directed cycle."""

    def __init__(self, cycle: list[str], message: str | None = None):
        self.cycle = list(cycle)
        super().__init__(message or f"import cycle detected: {' -> '.join(cycle)}")


class DualOracleDisagreementError(AssertionError):
    """Raised when the bitset ImportDAG and brute-force ReferenceImportDAGOracle disagree."""


@dataclass(frozen=True)
class ParsedImports:
    internal: tuple[str, ...]
    external: tuple[str, ...]
    all_imports: tuple[str, ...]
    has_self_import: bool = False


@dataclass(frozen=True)
class DualOracleVerificationReport:
    node_count: int
    edge_count: int
    max_depth: int
    root_count: int
    leaf_count: int
    pairs_checked: int
    acyclic: bool
    exact_match: bool


def parse_lean_imports(
    src: str,
    known_modules: set[str] | frozenset[str] | None = None,
    self_module: str | None = None,
) -> ParsedImports:
    """Parse Lean 4 `import ...` headers after stripping `--` and nested `/- ... -/` comments."""
    cleaned = strip_comments(src)
    internal: list[str] = []
    external: list[str] = []
    all_imp: list[str] = []
    seen: set[str] = set()
    self_imp = False

    for raw_ln in cleaned.splitlines():
        s = raw_ln.strip()
        if not s or s == "prelude":
            continue
        m = IMPORT_LINE_RE.match(s)
        if not m:
            break
        parts = [tok for tok in m.group(1).split() if tok != "all"]
        for target in parts:
            if self_module is not None and target == self_module:
                self_imp = True
                continue
            if target in seen:
                continue
            seen.add(target)
            all_imp.append(target)
            if known_modules is None or target in known_modules:
                internal.append(target)
            else:
                external.append(target)
    return ParsedImports(
        internal=tuple(internal),
        external=tuple(external),
        all_imports=tuple(all_imp),
        has_self_import=self_imp,
    )


class ImportDAG:
    """Exact multi-file Lean 4 import DAG G = (V, E) with O(1) bitset transitive reachability.

    Edge orientation: `(u, v) in E` (`u -> v`, `u <=_G v`) means module `v` imports module `u`
    (`u` is an ancestor/provider of `v`; `v` is a descendant/consumer of `u`).
    """

    def __init__(self, module_sources: dict[str, str]):
        self.nodes: tuple[str, ...] = tuple(sorted(module_sources))
        self.idx: dict[str, int] = {m: i for i, m in enumerate(self.nodes)}
        known = frozenset(self.nodes)

        direct_in: dict[str, list[str]] = {m: [] for m in self.nodes}
        direct_out: dict[str, list[str]] = {m: [] for m in self.nodes}
        ext_map: dict[str, tuple[str, ...]] = {}
        edge_count = 0

        for mod in self.nodes:
            parsed = parse_lean_imports(module_sources[mod], known_modules=known, self_module=mod)
            if parsed.has_self_import:
                raise ImportCycleError([mod, mod])
            ext_map[mod] = parsed.external
            for prov in parsed.internal:
                direct_in[mod].append(prov)
                direct_out[prov].append(mod)
                edge_count += 1

        self.direct_imports_map: dict[str, tuple[str, ...]] = {
            m: tuple(direct_in[m]) for m in self.nodes
        }
        self.direct_importers_map: dict[str, tuple[str, ...]] = {
            m: tuple(direct_out[m]) for m in self.nodes
        }
        self.external_imports_map: dict[str, tuple[str, ...]] = ext_map
        self.edge_count: int = edge_count

        in_deg = {m: len(direct_in[m]) for m in self.nodes}
        queue = collections.deque([m for m in self.nodes if in_deg[m] == 0])
        topo: list[str] = []
        while queue:
            u = queue.popleft()
            topo.append(u)
            for v in direct_out[u]:
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    queue.append(v)

        if len(topo) != len(self.nodes):
            cycle = self._extract_cycle_witness(direct_out, set(self.nodes) - set(topo))
            raise ImportCycleError(cycle)

        self.topological_order: tuple[str, ...] = tuple(topo)

        anc_mask: dict[str, int] = {}
        depths: dict[str, int] = {}
        trans_ext: dict[str, frozenset[str]] = {}
        for v in self.topological_order:
            am = 1 << self.idx[v]
            d_val = 0
            ext_acc = set(ext_map[v])
            for u in direct_in[v]:
                am |= anc_mask[u]
                if depths[u] + 1 > d_val:
                    d_val = depths[u] + 1
                ext_acc |= trans_ext[u]
            anc_mask[v] = am
            depths[v] = d_val
            trans_ext[v] = frozenset(ext_acc)

        desc_mask: dict[str, int] = {}
        for u in reversed(self.topological_order):
            dm = 1 << self.idx[u]
            for v in direct_out[u]:
                dm |= desc_mask[v]
            desc_mask[u] = dm

        self.anc_mask = anc_mask
        self.desc_mask = desc_mask
        self.depths = depths
        self.max_depth: int = max(depths.values(), default=0)
        self.transitive_external_imports = trans_ext
        self.pkg_map: dict[str, str] = {
            m: (".".join(m.split(".")[:-1]) if "." in m else "") for m in self.nodes
        }
        imp_pkgs: dict[str, frozenset[str]] = {}
        for v in self.topological_order:
            pset = {self.pkg_map[v]}
            for u in direct_in[v]:
                pset |= imp_pkgs[u]
            imp_pkgs[v] = frozenset(pset)
        self.imported_packages = imp_pkgs

    @staticmethod
    def _extract_cycle_witness(adj: dict[str, list[str]], candidates: set[str]) -> list[str]:
        state: dict[str, int] = {}
        parent: dict[str, str] = {}
        for start in sorted(candidates):
            if state.get(start, 0) != 0:
                continue
            stack: list[tuple[str, int]] = [(start, 0)]
            state[start] = 1
            while stack:
                u, pos = stack[-1]
                nbrs = [w for w in adj[u] if w in candidates]
                if pos < len(nbrs):
                    stack[-1] = (u, pos + 1)
                    w = nbrs[pos]
                    st = state.get(w, 0)
                    if st == 1:
                        cyc = [w, u]
                        cur = u
                        while cur != w and cur in parent:
                            cur = parent[cur]
                            cyc.append(cur)
                        cyc.reverse()
                        return cyc
                    if st == 0:
                        parent[w] = u
                        state[w] = 1
                        stack.append((w, 0))
                else:
                    state[u] = 2
                    stack.pop()
        rem = sorted(candidates)
        return [rem[0], rem[0]] if rem else []

    def mask_to_modules(self, mask: int) -> list[str]:
        out: list[str] = []
        m = mask
        while m:
            lsb = m & -m
            bit_idx = lsb.bit_length() - 1
            out.append(self.nodes[bit_idx])
            m ^= lsb
        return out

    def modules_to_mask(self, mods: Iterable[str]) -> int:
        mask = 0
        for m in mods:
            mask |= 1 << self.idx[m]
        return mask

    def reaches(self, provider: str, consumer: str) -> bool:
        """True iff `provider <=_G consumer` (`consumer` transitively imports `provider`, or equal)."""
        return bool((self.anc_mask[consumer] >> self.idx[provider]) & 1)

    def ancestors(self, mod: str) -> frozenset[str]:
        return frozenset(self.mask_to_modules(self.anc_mask[mod]))

    def strict_ancestors(self, mod: str) -> frozenset[str]:
        return frozenset(self.mask_to_modules(self.anc_mask[mod] & ~(1 << self.idx[mod])))

    def descendants(self, mod: str) -> frozenset[str]:
        return frozenset(self.mask_to_modules(self.desc_mask[mod]))

    def roots(self) -> list[str]:
        return [m for m in self.nodes if not self.direct_imports_map[m]]

    def leaves(self) -> list[str]:
        return [m for m in self.nodes if not self.direct_importers_map[m]]

    def common_ancestors(self, mods: Iterable[str]) -> list[str]:
        mod_list = list(mods)
        if not mod_list:
            return []
        ca_mask = self.anc_mask[mod_list[0]]
        for m in mod_list[1:]:
            ca_mask &= self.anc_mask[m]
        return self.mask_to_modules(ca_mask)

    def lowest_common_ancestors(self, mods: Iterable[str]) -> list[str]:
        """Maximal common ancestors under `<=_G` (deepest shared imports closest to `mods`)."""
        mod_list = list(mods)
        if not mod_list:
            return []
        ca_mask = self.anc_mask[mod_list[0]]
        for m in mod_list[1:]:
            ca_mask &= self.anc_mask[m]
        candidates = self.mask_to_modules(ca_mask)
        return [a for a in candidates if (self.desc_mask[a] & ca_mask) == (1 << self.idx[a])]

    def minimal_import_cover(self, mods: Iterable[str]) -> list[str]:
        """Maximal anti-chain of `mods` under `<=_G` (minimal set of `import`s covering `mods`)."""
        uniq = sorted(set(mods))
        if len(uniq) <= 1:
            return uniq
        mask = self.modules_to_mask(uniq)
        return [u for u in uniq if (self.desc_mask[u] & mask) == (1 << self.idx[u])]

    def can_add_edges_acyclic(self, new_edges: Iterable[tuple[str, str]]) -> bool:
        """Return True iff adding directed dependency edges `(u, v)` (`v` imports `u`) keeps `G` a DAG."""
        edges = [(u, v) for u, v in set(new_edges)]
        if not edges:
            return True
        if any(u == v for u, v in edges):
            return False
        sources = {u for u, _ in edges}
        if len(sources) == 1:
            h = next(iter(sources))
            if h in self.idx and all(v in self.idx for _, v in edges):
                c_mask = 0
                for _, v in edges:
                    c_mask |= 1 << self.idx[v]
                return (self.anc_mask[h] & c_mask) == 0

        all_nodes = set(self.nodes) | {u for u, _ in edges} | {v for _, v in edges}
        adj: dict[str, set[str]] = {n: set(self.direct_importers_map.get(n, ())) for n in all_nodes}
        in_deg: dict[str, int] = {n: len(self.direct_imports_map.get(n, ())) for n in all_nodes}
        for u, v in edges:
            if v not in adj[u]:
                adj[u].add(v)
                in_deg[v] = in_deg.get(v, 0) + 1
        q = collections.deque([n for n, d in in_deg.items() if d == 0])
        visited = 0
        while q:
            u = q.popleft()
            visited += 1
            for w in adj[u]:
                in_deg[w] -= 1
                if in_deg[w] == 0:
                    q.append(w)
        return visited == len(all_nodes)


class ReferenceImportDAGOracle:
    """Independent brute-force graph-theoretic reference oracle (zero shared state with `ImportDAG`).

    Used under the Thoughtscape Universal Dual-Oracle Differential Standard to cross-check
    import parsing, cycle detection, all-pairs transitive closure, depths, and LCA placements.
    """

    def __init__(self, module_sources: dict[str, str]):
        self.nodes: tuple[str, ...] = tuple(sorted(module_sources))
        node_set = set(self.nodes)
        self.adj: dict[str, set[str]] = {m: set() for m in self.nodes}
        self.rev_adj: dict[str, set[str]] = {m: set() for m in self.nodes}
        self.has_cycle = False

        for mod, raw_src in module_sources.items():
            for imp in self._independent_extract_imports(raw_src):
                if imp == mod:
                    self.has_cycle = True
                elif imp in node_set:
                    self.adj[imp].add(mod)
                    self.rev_adj[mod].add(imp)

        self.edge_count = sum(len(v) for v in self.adj.values())
        if not self.has_cycle:
            self.has_cycle = self._dfs_has_cycle()

        self.closure: dict[str, set[str]] = {}
        for start in self.nodes:
            seen = {start}
            dq = collections.deque([start])
            while dq:
                cur = dq.popleft()
                for nxt in self.adj[cur]:
                    if nxt not in seen:
                        seen.add(nxt)
                        dq.append(nxt)
            self.closure[start] = seen

        self.depths: dict[str, int] = {}
        if not self.has_cycle:
            self.depths = self._compute_depths_relaxation()
            self.max_depth = max(self.depths.values(), default=0)
        else:
            self.max_depth = -1

    @staticmethod
    def _independent_extract_imports(raw_src: str) -> list[str]:
        # Independent character-level comment scrubber + header scanner
        buf: list[str] = []
        i = 0
        n = len(raw_src)
        blk = 0
        in_str = False
        while i < n:
            if blk > 0:
                if raw_src[i : i + 2] == "/-":
                    blk += 1
                    i += 2
                elif raw_src[i : i + 2] == "-/":
                    blk -= 1
                    i += 2
                else:
                    if raw_src[i] == "\n":
                        buf.append("\n")
                    i += 1
            elif in_str:
                if raw_src[i] == "\\":
                    i += 2
                elif raw_src[i] == '"':
                    in_str = False
                    i += 1
                else:
                    i += 1
            else:
                if raw_src[i] == '"':
                    in_str = True
                    i += 1
                elif raw_src[i : i + 2] == "--":
                    nl = raw_src.find("\n", i + 2)
                    if nl < 0:
                        break
                    buf.append("\n")
                    i = nl + 1
                elif raw_src[i : i + 2] == "/-":
                    blk = 1
                    i += 2
                else:
                    buf.append(raw_src[i])
                    i += 1
        out: list[str] = []
        for ln in "".join(buf).splitlines():
            st = ln.strip()
            if not st or st == "prelude":
                continue
            for pfx in ("public import ", "meta import ", "import "):
                if st.startswith(pfx):
                    for tok in st[len(pfx) :].split():
                        if tok != "all" and tok not in out:
                            out.append(tok)
                    break
            else:
                break
        return out

    def _dfs_has_cycle(self) -> bool:
        color = {m: 0 for m in self.nodes}

        def visit(u: str) -> bool:
            color[u] = 1
            for w in self.adj[u]:
                if color[w] == 1:
                    return True
                if color[w] == 0 and visit(w):
                    return True
            color[u] = 2
            return False

        import sys

        old_lim = sys.getrecursionlimit()
        if len(self.nodes) + 500 > old_lim:
            sys.setrecursionlimit(len(self.nodes) + 1000)
        try:
            return any(color[m] == 0 and visit(m) for m in self.nodes)
        finally:
            sys.setrecursionlimit(old_lim)

    def _compute_depths_relaxation(self) -> dict[str, int]:
        in_deg = {m: len(self.rev_adj[m]) for m in self.nodes}
        dq = collections.deque([m for m in self.nodes if in_deg[m] == 0])
        d = {m: 0 for m in self.nodes}
        while dq:
            u = dq.popleft()
            for w in self.adj[u]:
                if d[u] + 1 > d[w]:
                    d[w] = d[u] + 1
                in_deg[w] -= 1
                if in_deg[w] == 0:
                    dq.append(w)
        return d

    def reaches(self, provider: str, consumer: str) -> bool:
        return consumer in self.closure[provider]

    def lowest_common_ancestors(self, mods: Sequence[str]) -> list[str]:
        if not mods:
            return []
        ca = [u for u in self.nodes if all(m in self.closure[u] for m in mods)]
        return [
            a
            for a in ca
            if not any(b != a and b in self.closure[a] for b in ca)
        ]

    def verify_placement(
        self,
        host: str,
        consumers: Sequence[str],
        dependencies: Sequence[str],
    ) -> tuple[bool, str]:
        if self.has_cycle:
            return False, "cycle detected in post-placement import graph"
        if host not in self.closure:
            return False, f"host {host!r} missing from import graph"
        for dep in dependencies:
            if dep not in self.closure or host not in self.closure[dep]:
                return False, f"dependency {dep!r} does not reach host {host!r}"
        for cons in consumers:
            if cons not in self.closure or cons not in self.closure[host]:
                return False, f"host {host!r} does not reach consumer {cons!r}"
        return True, "ok"


def verify_dual_oracle(
    module_sources: dict[str, str],
    lca_queries: Iterable[Sequence[str]] = (),
) -> tuple[ImportDAG, ReferenceImportDAGOracle, DualOracleVerificationReport]:
    """Run both `ImportDAG` and `ReferenceImportDAGOracle` side-by-side and assert exact agreement."""
    oracle = ReferenceImportDAGOracle(module_sources)
    dag_cycle = False
    dag: ImportDAG | None = None
    try:
        dag = ImportDAG(module_sources)
    except ImportCycleError:
        dag_cycle = True

    if dag_cycle != oracle.has_cycle:
        raise DualOracleDisagreementError(
            f"cycle disagreement: ImportDAG={dag_cycle} vs ReferenceImportDAGOracle={oracle.has_cycle}"
        )
    if dag_cycle or dag is None:
        rep = DualOracleVerificationReport(
            node_count=len(oracle.nodes),
            edge_count=oracle.edge_count,
            max_depth=-1,
            root_count=0,
            leaf_count=0,
            pairs_checked=0,
            acyclic=False,
            exact_match=True,
        )
        raise ImportCycleError(["<cycle>"], f"verified cyclic graph ({rep.node_count} nodes)")

    if dag.nodes != oracle.nodes:
        raise DualOracleDisagreementError("vertex set mismatch between bitset DAG and reference oracle")
    if dag.edge_count != oracle.edge_count:
        raise DualOracleDisagreementError(
            f"edge count mismatch: bitset={dag.edge_count} vs reference={oracle.edge_count}"
        )
    if dag.max_depth != oracle.max_depth or dag.depths != oracle.depths:
        raise DualOracleDisagreementError("DAG depth mismatch between bitset DAG and reference oracle")

    # Compare full transitive closure across all |V| x |V| pairs
    pairs_checked = len(dag.nodes) * len(dag.nodes)
    for u in dag.nodes:
        dag_desc = dag.descendants(u)
        ref_desc = oracle.closure[u]
        if dag_desc != ref_desc:
            diff = dag_desc ^ ref_desc
            raise DualOracleDisagreementError(
                f"reachability mismatch from {u!r} on {sorted(diff)[:5]}"
            )

    for q in lca_queries:
        q_seq = list(q)
        if dag.lowest_common_ancestors(q_seq) != oracle.lowest_common_ancestors(q_seq):
            raise DualOracleDisagreementError(f"LCA mismatch on query {q_seq!r}")

    report = DualOracleVerificationReport(
        node_count=len(dag.nodes),
        edge_count=dag.edge_count,
        max_depth=dag.max_depth,
        root_count=len(dag.roots()),
        leaf_count=len(dag.leaves()),
        pairs_checked=pairs_checked,
        acyclic=True,
        exact_match=True,
    )
    return dag, oracle, report


# ---------------------------------------------------------------------------
# Weisfeiler-Lehman / Merkle AST Subtree Hashing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ASTNode:
    kind: str
    label: str
    children: tuple["ASTNode", ...] = ()


def _normal_to_ast(n: NormalNode) -> ASTNode:
    if n.leaf is not None:
        return ASTNode("atom", n.leaf)
    kids = [_normal_to_ast(c) for c in n.kids]
    if n.op in ("+", "*", "=", "≠", "∧", "∨", "↔"):
        kids.sort(key=lambda c: (c.kind, c.label, len(c.children)))
    return ASTNode("op", str(n.op), tuple(kids))


def _tokens_to_bracket_ast(tok_seq: Sequence[str]) -> ASTNode:
    stack: list[list[ASTNode]] = [[]]
    runs: list[list[str]] = [[]]
    open_tags: list[str] = ["root"]
    open_to_close = {"(": ")", "[": "]", "{": "}", "⦃": "⦄", "⟨": "⟩"}
    close_set = set(open_to_close.values())

    def flush_top() -> None:
        if runs[-1]:
            stack[-1].append(ASTNode("phrase", " ".join(runs[-1])))
            runs[-1].clear()

    for t in tok_seq:
        if t in open_to_close:
            flush_top()
            stack.append([])
            runs.append([])
            open_tags.append(t)
        elif t in close_set and len(stack) > 1:
            flush_top()
            runs.pop()
            children = tuple(stack.pop())
            tag = open_tags.pop()
            stack[-1].append(ASTNode("group", tag, children))
        else:
            runs[-1].append(t)
    flush_top()
    while len(stack) > 1:
        runs.pop()
        children = tuple(stack.pop())
        tag = open_tags.pop()
        if runs[-1]:
            stack[-1].append(ASTNode("phrase", " ".join(runs[-1])))
            runs[-1].clear()
        stack[-1].append(ASTNode("group", tag, children))
    return ASTNode("seq", "", tuple(stack[0]))


def expr_to_ast(expr_text: str) -> ASTNode:
    """Parse a Lean 4 expression into an AC-aware AST for Weisfeiler-Lehman subtree hashing."""
    norm = parse_normal_expr(expr_text)
    if norm is not None:
        return _normal_to_ast(norm)
    return _tokens_to_bracket_ast(tokens(expr_text))


def proof_to_ast(body_norm: str) -> ASTNode:
    """Parse an alpha-normalized proof body into a hierarchical tactic/term AST."""
    s = body_norm.strip()
    if s.startswith("by ") or s.startswith("by\n") or s == "by":
        step_texts = [p.strip() for p in re.split(r"(?:;|\n)+", s[2:].strip()) if p.strip()]
        children = []
        for st in step_texts:
            toks = tokens(st)
            head = toks[0] if toks else ""
            children.append(ASTNode("tactic", head, (_tokens_to_bracket_ast(toks[1:]),)))
        return ASTNode("by", "tactic_seq", tuple(children))
    return expr_to_ast(s)


def weisfeiler_lehman_ast_hash(root: ASTNode, rounds: int = 2) -> str:
    """Compute bottom-up Merkle + 1-WL neighborhood-refined structural hash of `root`."""
    postorder: list[ASTNode] = []
    parent_idx: dict[int, int] = {}
    children_idx: list[list[int]] = []

    def collect(node: ASTNode, p_i: int) -> int:
        my_i = len(postorder)
        postorder.append(node)
        children_idx.append([])
        if p_i >= 0:
            parent_idx[my_i] = p_i
        for ch in node.children:
            c_i = collect(ch, my_i)
            children_idx[my_i].append(c_i)
        return my_i

    collect(root, -1)
    n = len(postorder)

    # Round 0: bottom-up Merkle hash
    colors = [""] * n
    for i in range(n - 1, -1, -1):
        nd = postorder[i]
        kid_str = ",".join(colors[c] for c in children_idx[i])
        raw = f"{nd.kind}:{nd.label}[{kid_str}]"
        colors[i] = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    # Rounds 1..R: 1-WL refinement incorporating parent + ordered children colors
    for _ in range(rounds):
        nxt = [""] * n
        for i in range(n):
            p_col = colors[parent_idx[i]] if i in parent_idx else "ROOT"
            kid_str = ",".join(colors[c] for c in children_idx[i])
            raw = f"{colors[i]}|P:{p_col}|C:[{kid_str}]"
            nxt[i] = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        colors = nxt

    return colors[0]


def alpha_normalize_signature_and_body(d: Decl, compute_wl: bool = True) -> tuple[str, str, str, list[tuple[str, str, int]]] | None:
    """Canonicalize both signature binders (`_b0, _b1, ...`) and local proof binders (`_v0, ...`).

    Returns `(norm_sig, norm_body, wl_hash, binder_shape)` or `None` if equation-compiler / unparseable.
    """
    if d.assign_sep != ":=":
        return None
    try:
        binders, rest = parse_binders(d.signature)
    except ValueError:
        return None
    rest_s = rest.strip()
    if not rest_s.startswith(":"):
        return None
    ret_type = rest_s[1:].strip()

    b_map: dict[str, str] = {}
    b_shape: list[tuple[str, str, int]] = []
    norm_binder_parts: list[str] = []
    close_for = {"(": ")", "{": "}", "[": "]", "⦃": "⦄"}

    for b in binders:
        inner = strip_comments(b.text[1:-1]).strip()
        colon = inner.find(":")
        if b.kind == "[" and not b.names:
            b_type = _subst(inner, b_map)
            norm_b_type = normalize_ws(b_type)
            b_shape.append(("[", norm_b_type, 0))
            norm_binder_parts.append(f"[{norm_b_type}]")
            continue
        if colon >= 0:
            b_type = normalize_ws(_subst(inner[colon + 1 :].strip(), b_map))
        else:
            b_type = ""
        canon_names: list[str] = []
        for nm in b.names:
            if nm == "_":
                canon_names.append("_")
            else:
                cn = f"_b{len(b_map)}"
                b_map[nm] = cn
                canon_names.append(cn)
        b_shape.append((b.kind, b_type, len(b.names)))
        cl = close_for.get(b.kind, ")")
        if b_type:
            norm_binder_parts.append(f"{b.kind}{' '.join(canon_names)} : {b_type}{cl}")
        else:
            norm_binder_parts.append(f"{b.kind}{' '.join(canon_names)}{cl}")

    norm_ret = normalize_ws(_subst(strip_comments(ret_type), b_map))
    norm_sig = (" ".join(norm_binder_parts) + (" : " if norm_binder_parts else ": ") + norm_ret).strip()

    body_sub = _subst(strip_comments(d.body), b_map)
    norm_body = alpha_normalize_proof_body(body_sub)

    if compute_wl:
        ast_root = ASTNode("decl", "thm", (expr_to_ast(norm_sig), proof_to_ast(norm_body)))
        wl_digest = weisfeiler_lehman_ast_hash(ast_root, rounds=2)
    else:
        wl_digest = hashlib.sha256((norm_sig + "\n:=\n" + norm_body).encode("utf-8")).hexdigest()[:16]
    return norm_sig, norm_body, wl_digest, b_shape


# ---------------------------------------------------------------------------
# Module Scope, Namespace & Symbol Table Analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SymbolDef:
    module: str
    short_name: str
    fqn: str
    kind: str
    is_private: bool


@dataclass
class ModuleContext:
    module: str
    source: str
    lean_file: LeanFile
    decl_namespaces: dict[str, str]
    primary_namespace: str
    opened_namespaces: frozenset[str]
    open_lines: tuple[str, ...]
    has_noncomputable_section: bool
    section_variable_names: frozenset[str]
    defined_symbols: tuple[SymbolDef, ...]

    def fqn_of(self, decl_name: str) -> str:
        ns = self.decl_namespaces.get(decl_name, "")
        return f"{ns}.{decl_name}" if ns else decl_name

    def can_use_unqualified(
        self,
        target_ns: str,
        short_name: str,
        consumer_decl: str | None = None,
        ignoring_short_names: set[str] | frozenset[str] = frozenset(),
    ) -> bool:
        existing_local = {s.short_name for s in self.defined_symbols} - set(ignoring_short_names)
        if short_name in existing_local:
            return False
        if not target_ns:
            return True
        cur_ns = self.decl_namespaces.get(consumer_decl or "", self.primary_namespace)
        if cur_ns == target_ns or cur_ns.startswith(target_ns + "."):
            return True
        return target_ns in self.opened_namespaces


def _extract_variable_names(var_args: str) -> set[str]:
    out: set[str] = set()
    try:
        bs, _ = parse_binders(var_args)
        for b in bs:
            for nm in b.names:
                if nm != "_":
                    out.add(nm)
    except ValueError:
        pass
    return out


def scan_module_context(module: str, src: str) -> ModuleContext:
    """Parse `src` into `LeanFile` and track active `namespace`/`section`/`open`/`variable` scopes."""
    lf = LeanFile.parse(src)
    frames: list[tuple[str, str]] = []  # ("ns" | "sec", raw_name)
    decl_ns: dict[str, str] = {}
    ns_counts: collections.Counter[str] = collections.Counter()
    opened: set[str] = set()
    open_lines: list[str] = []
    has_noncomp = False
    sec_vars: set[str] = set()
    symbols: list[SymbolDef] = []

    def active_ns() -> str:
        parts = [nm for kind, nm in frames if kind == "ns" and nm]
        return ".".join(parts)

    def process_raw_line(raw_ln: str) -> None:
        nonlocal has_noncomp
        st = raw_ln.strip()
        if not st:
            return
        m_ns = NAMESPACE_CMD_RE.match(st)
        if m_ns:
            sec_kw, sec_nm, ns_nm, end_nm = m_ns.groups()
            if sec_kw:
                if "noncomputable" in sec_kw:
                    has_noncomp = True
                frames.append(("sec", sec_nm or ""))
            elif ns_nm:
                frames.append(("ns", ns_nm))
            else:
                # `end` or `end Foo.Bar`
                if end_nm:
                    # If a multi-segment namespace `Foo.Bar` was pushed in one command or nested, pop matching suffix
                    if frames and frames[-1][1] == end_nm:
                        frames.pop()
                    else:
                        segs = end_nm.split(".")
                        for seg in reversed(segs):
                            if frames and frames[-1][1] == seg:
                                frames.pop()
                elif frames:
                    frames.pop()
            return

        m_op = OPEN_CMD_RE.match(st)
        if m_op:
            if st not in open_lines:
                open_lines.append(st)
            body_op = m_op.group(1)
            # Strip `(a b)` selective open lists or `in` clauses
            if st.endswith(" in"):
                return
            cleaned_op = re.sub(r"\([^)]*\)", " ", body_op)
            for tok in cleaned_op.split():
                if tok not in ("scoped", "hiding", "renaming") and re.match(r"^[A-Za-z_][A-Za-z0-9_'.]*$", tok):
                    opened.add(tok)
                    cur = active_ns()
                    if cur:
                        opened.add(f"{cur}.{tok}")
            return

        m_var = VARIABLE_CMD_RE.match(st)
        if m_var:
            sec_vars.update(_extract_variable_names(m_var.group(1)))
            return

        m_sym = TOP_SYMBOL_DEF_RE.match(st)
        if m_sym and (len(raw_ln) == len(raw_ln.lstrip(" \t"))):
            kw = m_sym.group("kw")
            nm = m_sym.group("name")
            is_priv = bool(re.search(r"\bprivate\b", st[: m_sym.start("kw")]))
            cur = active_ns()
            fqn = f"{cur}.{nm}" if cur else nm
            symbols.append(SymbolDef(module, nm, fqn, kw, is_priv))

    for chunk in lf.chunks:
        if isinstance(chunk, Decl):
            for pln in strip_comments(chunk.prefix).splitlines():
                pst = pln.strip()
                if pst and not pst.endswith(" in"):
                    process_raw_line(pln)
            cur = active_ns()
            decl_ns[chunk.name] = cur
            ns_counts[cur] += 1
            is_priv = bool(re.search(r"\bprivate\b", strip_comments(chunk.prefix)))
            fqn = f"{cur}.{chunk.name}" if cur else chunk.name
            symbols.append(SymbolDef(module, chunk.name, fqn, chunk.keyword, is_priv))
        else:
            for rln in strip_comments(chunk).splitlines():
                process_raw_line(rln)

    if ns_counts:
        primary_ns = ns_counts.most_common(1)[0][0]
    else:
        # Even if a module has only `def`s and zero `theorem`s, infer primary namespace from its symbols!
        sym_ns = [".".join(s.fqn.split(".")[:-1]) for s in symbols if "." in s.fqn]
        primary_ns = collections.Counter(sym_ns).most_common(1)[0][0] if sym_ns else ""

    return ModuleContext(
        module=module,
        source=src,
        lean_file=lf,
        decl_namespaces=decl_ns,
        primary_namespace=primary_ns,
        opened_namespaces=frozenset(opened),
        open_lines=tuple(open_lines),
        has_noncomputable_section=has_noncomp,
        section_variable_names=frozenset(sec_vars),
        defined_symbols=tuple(symbols),
    )


def _decl_is_private(d: Decl) -> bool:
    return bool(re.search(r"\bprivate\b", strip_comments(d.prefix)))


# ---------------------------------------------------------------------------
# Cross-File Clone & Anti-Unification Discovery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CloneOccurrence:
    module: str
    decl_name: str
    is_private_decl: bool
    namespace: str
    token_cost: int
    have_index: int | None = None
    have_name: str | None = None
    var_order: tuple[str, ...] = ()
    hyp_names: tuple[str, ...] = ()
    needs_ac_bridge: bool = False


@dataclass(frozen=True)
class CrossFileCloneCluster:
    cluster_id: str
    kind: str  # "decl_clone" | "have_clone" | "ac_have_clone"
    wl_hash: str
    target_namespace: str
    suggested_name: str
    hoisted_signature: str
    hoisted_body: str
    hoisted_keyword: str
    requires_noncomputable: bool
    occurrences: tuple[CloneOccurrence, ...]
    symbol_dependencies: tuple[str, ...]
    common_external_imports: tuple[str, ...]
    common_open_lines: tuple[str, ...]
    has_local_blocker: bool = False

    @property
    def consumer_modules(self) -> tuple[str, ...]:
        return tuple(sorted({occ.module for occ in self.occurrences}))

    @property
    def raw_duplicate_tokens(self) -> int:
        return sum(occ.token_cost for occ in self.occurrences)


def _bound_identifiers_in_decl(d: Decl) -> set[str]:
    bound: set[str] = {d.name}
    try:
        bs, _ = parse_binders(d.signature)
        for b in bs:
            bound.update(nm for nm in b.names if nm != "_")
    except ValueError:
        pass
    clean_b = strip_comments(d.body)
    for m in LOCAL_BINDER_RE.finditer(clean_b):
        bound.add(m.group(1))
    return bound


def _infer_symbol_dependencies(
    free_idents: set[str],
    consumer_mods: Sequence[str],
    dag: ImportDAG,
    contexts: dict[str, ModuleContext],
    sym_by_short: dict[str, list[SymbolDef]],
    sym_by_fqn: dict[str, list[SymbolDef]],
    exclude_self_decls: set[tuple[str, str]] | None = None,
) -> tuple[tuple[str, ...], bool]:
    """Resolve repository modules `D(T)` providing symbols referenced in `free_idents`.

    Returns `(sorted_dependency_modules, has_local_blocker)`.
    `has_local_blocker` is True if `free_idents` references a file-local `variable` or an
    unshared local declaration defined only inside a consumer module (not available in ancestors).
    """
    excl = exclude_self_decls or set()
    common_anc = set(dag.common_ancestors(consumer_mods))
    deps: set[str] = set()

    for m in consumer_mods:
        if free_idents & contexts[m].section_variable_names:
            return (), True

    for ident in sorted(free_idents):
        if ident in LEAN_KEYWORDS or ident.isdigit():
            continue
        if "." in ident and ident in sym_by_fqn:
            provs = [s for s in sym_by_fqn[ident] if not s.is_private and s.module in common_anc]
            if len(provs) == 1:
                deps.add(provs[0].module)
                continue

        defs = sym_by_short.get(ident)
        if not defs:
            continue

        # Check if `ident` is defined as a private helper or local symbol inside any consumer module
        shared_provs = [
            s
            for s in defs
            if not s.is_private
            and s.module in common_anc
            and (s.module, s.short_name) not in excl
        ]
        if shared_provs:
            if len(shared_provs) == 1:
                deps.add(shared_provs[0].module)
            else:
                # Disambiguate using active/opened namespaces of the first consumer
                c0 = contexts[consumer_mods[0]]
                ns_matched = [
                    s
                    for s in shared_provs
                    if s.fqn == ident
                    or (c0.primary_namespace and s.fqn == f"{c0.primary_namespace}.{ident}")
                    or any(s.fqn == f"{op}.{ident}" for op in c0.opened_namespaces)
                ]
                chosen_pool = ns_matched if len(ns_matched) == 1 else shared_provs
                if len(chosen_pool) == 1:
                    deps.add(chosen_pool[0].module)
                else:
                    # Pick minimal ancestor if comparable
                    cover = dag.minimal_import_cover([s.module for s in chosen_pool])
                    if len(cover) == 1:
                        deps.add(cover[0])
            continue

        # No shared ancestor defines `ident`, yet some consumer defines `ident` locally!
        local_defs = [
            s
            for s in defs
            if s.module in consumer_mods and (s.module, s.short_name) not in excl
        ]
        if local_defs:
            return (), True

    return tuple(sorted(deps)), False


def _local_bound_before_line(lines: list[str], end_idx: int) -> tuple[set[str], bool]:
    """Return `(bound_names, has_untyped_have)` introduced in `lines[:end_idx]`."""
    bound: set[str] = set()
    has_untyped_have = False
    prefix_txt = strip_comments("\n".join(lines[:end_idx]))
    for m in LOCAL_BINDER_RE.finditer(prefix_txt):
        bound.add(m.group(1))
    for h in parse_haves(lines):
        if h.start < end_idx:
            bound.add(h.name)
    for ln in lines[:end_idx]:
        st = strip_comments(ln).lstrip()
        if st.startswith("have ") or st.startswith("have\t"):
            # If there is no `:` before `:=`, it is an untyped `have h := ...`
            assign = st.find(":=")
            if assign > 0 and ":" not in st[:assign]:
                has_untyped_have = True
        for pat in (r"^(?:obtain|rcases)\s+⟨([^⟩]+)⟩", r"^set\s+([A-Za-z_][A-Za-z0-9_']*)"):
            mm = re.match(pat, st)
            if mm:
                for w in re.findall(r"[A-Za-z_][A-Za-z0-9_']*", mm.group(1)):
                    if w != "rfl":
                        bound.add(w)
    return bound, has_untyped_have


def discover_cross_file_clones(
    module_sources: dict[str, str],
    dag: ImportDAG | None = None,
    contexts: dict[str, ModuleContext] | None = None,
    min_tokens: int = 12,
) -> list[CrossFileCloneCluster]:
    """Discover cross-file isomorphic declaration clones and AC/alpha-anti-unified `have` clones."""
    dag = dag or ImportDAG(module_sources)
    contexts = contexts or {m: scan_module_context(m, module_sources[m]) for m in dag.nodes}

    sym_by_short: dict[str, list[SymbolDef]] = collections.defaultdict(list)
    sym_by_fqn: dict[str, list[SymbolDef]] = collections.defaultdict(list)
    for m in dag.nodes:
        for s in contexts[m].defined_symbols:
            sym_by_short[s.short_name].append(s)
            sym_by_fqn[s.fqn].append(s)

    # 1. Cross-File Declaration Clones (`decl_clone`)
    decl_buckets: dict[
        tuple[str, str, str],
        list[tuple[str, Decl, bool, str, int]],
    ] = collections.defaultdict(list)

    for mod in dag.nodes:
        ctx = contexts[mod]
        for d in ctx.lean_file.decls():
            if ATTR_OR_UNSAFE_RE.search(strip_comments(d.prefix)):
                continue
            norm_info = alpha_normalize_signature_and_body(d, compute_wl=False)
            if norm_info is None:
                continue
            norm_sig, norm_body, wl_hash, _b_shape = norm_info
            tok_cost = len(tokens(d.render()))
            if tok_cost < min_tokens:
                continue
            is_priv = _decl_is_private(d)
            ns = ctx.decl_namespaces.get(d.name, "")
            decl_buckets[(wl_hash, norm_sig, norm_body)].append((mod, d, is_priv, ns, tok_cost))

    clusters: list[CrossFileCloneCluster] = []
    clustered_decls: set[tuple[str, str]] = set()

    for (_fast_h, _nsig, _nbody), items in decl_buckets.items():
        distinct_mods = sorted({m for m, _, _, _, _ in items})
        if len(distinct_mods) < 2:
            continue
        wl_hash = weisfeiler_lehman_ast_hash(
            ASTNode("decl", "thm", (expr_to_ast(_nsig), proof_to_ast(_nbody))), rounds=2
        )
        # Keep at most one canonical representative per module if identical within module, or include all
        for m, d, _, _, _ in items:
            clustered_decls.add((m, d.name))

        m0, d0, _priv0, ns0, _tc0 = items[0]
        ns_counter = collections.Counter(ns for _, _, _, ns, _ in items)
        target_ns = ns_counter.most_common(1)[0][0]
        # Prefer a template whose namespace matches target_ns
        tmpl_mod, tmpl_d = next(((m, d) for m, d, _, ns, _ in items if ns == target_ns), (m0, d0))

        bound = _bound_identifiers_in_decl(tmpl_d)
        raw_idents = set(IDENT_SCAN_RE.findall(strip_comments(tmpl_d.signature + " " + tmpl_d.body))) - bound
        excl_set = {(m, d.name) for m, d, _, _, _ in items}
        deps, blocked = _infer_symbol_dependencies(
            raw_idents, distinct_mods, dag, contexts, sym_by_short, sym_by_fqn, exclude_self_decls=excl_set
        )

        common_ext = set(dag.transitive_external_imports[distinct_mods[0]])
        for m in distinct_mods[1:]:
            common_ext &= dag.transitive_external_imports[m]

        common_opens = [
            ln
            for ln in contexts[tmpl_mod].open_lines
            if all(ln in contexts[m].open_lines for m in distinct_mods)
        ]
        req_noncomp = any(
            "noncomputable" in d.prefix or contexts[m].has_noncomputable_section
            for m, d, _, _, _ in items
        )

        occs = tuple(
            CloneOccurrence(
                module=m,
                decl_name=d.name,
                is_private_decl=is_p,
                namespace=ns,
                token_cost=tc,
            )
            for m, d, is_p, ns, tc in items
        )
        base_name = re.sub(r"'+$", "", tmpl_d.name) or tmpl_d.name
        clusters.append(
            CrossFileCloneCluster(
                cluster_id=f"decl:{wl_hash}",
                kind="decl_clone",
                wl_hash=wl_hash,
                target_namespace=target_ns,
                suggested_name=base_name,
                hoisted_signature=tmpl_d.signature,
                hoisted_body=tmpl_d.body,
                hoisted_keyword=tmpl_d.keyword,
                requires_noncomputable=req_noncomp,
                occurrences=occs,
                symbol_dependencies=deps,
                common_external_imports=tuple(sorted(common_ext)),
                common_open_lines=tuple(common_opens),
                has_local_blocker=blocked,
            )
        )

    # 2. Cross-File `have` & AC-Anti-Unified `have` Clones (`have_clone` / `ac_have_clone`)
    # Excludes haves inside already-clustered `decl_clone`s to prevent double counting.
    have_buckets: dict[
        tuple[str, str],
        list[tuple[str, Decl, list[str], int, Have, dict[str, tuple[str, str]], list[str]]],
    ] = collections.defaultdict(list)

    for mod in dag.nodes:
        ctx = contexts[mod]
        for d in ctx.lean_file.decls():
            if (mod, d.name) in clustered_decls:
                continue
            lines = d.tactic_lines()
            if lines is None:
                continue
            vars_map = _var_types(d)
            for h_idx, h in enumerate(parse_haves(lines)):
                if h.binders:
                    continue
                htoks = len(tokens("\n".join(lines[h.start : h.end])))
                if htoks < min_tokens:
                    continue
                can = _canonical(h.type, vars_map)
                if can is not None:
                    sh_key, order = can
                    var_sig = " || ".join(f"{vars_map[v][0]}:{normalize_ws(vars_map[v][1])}" for v in order)
                    full_type_key = f"VAR:{sh_key}||{var_sig}"
                    proof_sub_map = {v: f"_b{i}" for i, v in enumerate(order)}
                    norm_proof = alpha_normalize_proof_body(_subst(strip_comments(h.proof), proof_sub_map))
                else:
                    order = []
                    full_type_key = f"CLOSED:{normalize_ws(h.type)}"
                    norm_proof = alpha_normalize_proof_body(h.proof)

                have_buckets[(full_type_key, norm_proof)].append((mod, d, lines, h_idx, h, vars_map, order))

    for (type_key, norm_proof), h_items in have_buckets.items():
        distinct_mods = sorted({m for m, _, _, _, _, _, _ in h_items})
        if len(distinct_mods) < 2:
            continue

        # Filter items for local capture soundness and optional common hypotheses
        valid_items = []
        per_item_hyps: list[dict[str, tuple[str, str]]] = []
        for mod, d, lines, h_idx, h, vars_map, order in h_items:
            prior_bound, has_untyped = _local_bound_before_line(lines, h.start)
            if has_untyped and AMBIENT_HYP_TACTIC_RE.search(strip_comments(h.proof)):
                continue
            hyps_avail = _hyps(d, lines, h.start, vars_map)
            hyp_names_set = {nm for nm, _ in hyps_avail}
            # Any local identifier bound earlier in `d` that is NOT in `order` and NOT a typed hypothesis blocks extraction
            inner_bound = {m.group(1) for m in LOCAL_BINDER_RE.finditer(strip_comments(h.proof))}
            used_idents = set(IDENT_SCAN_RE.findall(strip_comments(h.type + " " + h.proof))) - inner_bound
            bad_locals = (used_idents & (prior_bound | set(vars_map))) - set(order) - hyp_names_set
            if bad_locals:
                continue

            needed_hyps = used_idents & hyp_names_set
            h_shape_map: dict[str, tuple[str, str]] = {}
            ok_hyps = True
            for hnm, hty in hyps_avail:
                if hnm in needed_hyps:
                    if not order:
                        sh_u = f"CLOSED_HYP:{normalize_ws(hty)}"
                    else:
                        sh_u = _shape_under(hty, order, vars_map)
                    if sh_u is None:
                        ok_hyps = False
                        break
                    h_shape_map[sh_u] = (hnm, hty)
                elif AMBIENT_HYP_TACTIC_RE.search(strip_comments(h.proof)) and order:
                    # Ambient tactics like `linarith` may need hypotheses mentioning `order`
                    sh_u = _shape_under(hty, order, vars_map)
                    if sh_u is not None and sh_u not in h_shape_map:
                        h_shape_map[sh_u] = (hnm, hty)
            if not ok_hyps:
                continue
            valid_items.append((mod, d, lines, h_idx, h, vars_map, order, needed_hyps))
            per_item_hyps.append(h_shape_map)

        valid_mods = sorted({x[0] for x in valid_items})
        if len(valid_mods) < 2:
            continue

        # Ensure every explicitly needed hypothesis shape is present across all kept instances
        req_shapes: set[str] = set()
        for idx_i, item in enumerate(valid_items):
            needed = item[7]
            for sh_k, (hnm, _) in per_item_hyps[idx_i].items():
                if hnm in needed:
                    req_shapes.add(sh_k)
        common_shapes = set(per_item_hyps[0])
        for mp in per_item_hyps[1:]:
            common_shapes &= set(mp)
        if not (req_shapes <= common_shapes):
            continue
        hyp_shapes = sorted(common_shapes) if (req_shapes or AMBIENT_HYP_TACTIC_RE.search(norm_proof)) else []

        m0, d0, lines0, _hidx0, h0, vars0, order0, _need0 = valid_items[0]
        used_toks = set(tokens(h0.type + " " + h0.proof))
        fresh = [v for v in FRESH_VARS if v not in used_toks and v not in vars0][: len(order0)]
        if len(fresh) < len(order0):
            continue
        vmap0 = dict(zip(order0, fresh))
        hnames = [f"hyp{i + 1}" for i in range(len(hyp_shapes))]
        hmap0 = {per_item_hyps[0][s_][0]: hn for s_, hn in zip(hyp_shapes, hnames)}

        binder_strs: list[str] = []
        for v in order0:
            bk, bt = vars0[v]
            op, cl = ("{", "}") if bk == "{" else ("(", ")")
            binder_strs.append(f"{op}{vmap0[v]} : {bt}{cl}")
        for s_, hn in zip(hyp_shapes, hnames):
            binder_strs.append(f"({hn} : {_subst(per_item_hyps[0][s_][1], vmap0)})")

        lemma_type = _subst(h0.type, vmap0)
        hoisted_sig = (" " + " ".join(binder_strs) if binder_strs else "") + f" : {lemma_type} "
        hoisted_body = render_proof(_subst(h0.proof, {**vmap0, **hmap0}), 2)

        ast_root = ASTNode("have_hoist", type_key[:32], (expr_to_ast(lemma_type), proof_to_ast(norm_proof)))
        wl_hash = weisfeiler_lehman_ast_hash(ast_root, rounds=2)

        ns_counter = collections.Counter(contexts[m].decl_namespaces.get(d.name, "") for m, d, *_ in valid_items)
        target_ns = ns_counter.most_common(1)[0][0]

        occs_list: list[CloneOccurrence] = []
        any_ac_bridge = False
        for idx_i, (m, d, lines, h_idx, h, _vm, order, _nd) in enumerate(valid_items):
            inst_type = _subst(lemma_type, dict(zip(fresh, order))) if order else lemma_type
            needs_bridge = normalize_ws(inst_type) != normalize_ws(h.type)
            if needs_bridge:
                any_ac_bridge = True
            h_args = tuple(per_item_hyps[idx_i][s_][0] for s_ in hyp_shapes)
            t_cost = len(tokens("\n".join(lines[h.start : h.end])))
            occs_list.append(
                CloneOccurrence(
                    module=m,
                    decl_name=d.name,
                    is_private_decl=_decl_is_private(d),
                    namespace=contexts[m].decl_namespaces.get(d.name, ""),
                    token_cost=t_cost,
                    have_index=h_idx,
                    have_name=h.name,
                    var_order=tuple(order),
                    hyp_names=h_args,
                    needs_ac_bridge=needs_bridge,
                )
            )

        bound_hoist = set(fresh) | set(hnames) | {
            m.group(1) for m in LOCAL_BINDER_RE.finditer(strip_comments(hoisted_body))
        }
        raw_idents = set(IDENT_SCAN_RE.findall(strip_comments(hoisted_sig + " " + hoisted_body))) - bound_hoist
        deps, blocked = _infer_symbol_dependencies(
            raw_idents, valid_mods, dag, contexts, sym_by_short, sym_by_fqn
        )
        common_ext = set(dag.transitive_external_imports[valid_mods[0]])
        for m in valid_mods[1:]:
            common_ext &= dag.transitive_external_imports[m]
        common_opens = [
            ln for ln in contexts[m0].open_lines if all(ln in contexts[m].open_lines for m in valid_mods)
        ]
        req_noncomp = any(contexts[m].has_noncomputable_section for m in valid_mods)
        clean_hname = h0.name if (not h0.anonymous and h0.name != "this") else "shared_step"
        sugg_name = f"shared_{re.sub(r'[^A-Za-z0-9_]', '_', clean_hname)}"

        clusters.append(
            CrossFileCloneCluster(
                cluster_id=f"have:{wl_hash}",
                kind="ac_have_clone" if any_ac_bridge else "have_clone",
                wl_hash=wl_hash,
                target_namespace=target_ns,
                suggested_name=sugg_name,
                hoisted_signature=hoisted_sig,
                hoisted_body=hoisted_body,
                hoisted_keyword="theorem",
                requires_noncomputable=req_noncomp,
                occurrences=tuple(occs_list),
                symbol_dependencies=deps,
                common_external_imports=tuple(sorted(common_ext)),
                common_open_lines=tuple(common_opens),
                has_local_blocker=blocked,
            )
        )

    clusters.sort(key=lambda c: (-c.raw_duplicate_tokens, c.cluster_id))
    return clusters


ATTR_OR_UNSAFE_RE = re.compile(
    r"@\[[^\]]*(?:simp|ext|instance|coe|elab|macro|app_unexpander|aesop|norm_cast|push_cast)"
)


# ---------------------------------------------------------------------------
# Cycle-Free Import-DAG Placement Solver
# ---------------------------------------------------------------------------


def module_package(mod: str) -> str:
    parts = mod.split(".")
    return ".".join(parts[:-1]) if len(parts) > 1 else ""


def common_package_prefix(mods: Sequence[str]) -> str:
    if not mods:
        return ""
    split_mods = [m.split(".")[:-1] for m in mods]
    prefix: list[str] = []
    for segs in zip(*split_mods):
        if len(set(segs)) == 1:
            prefix.append(segs[0])
        else:
            break
    return ".".join(prefix)


def respects_module_layering(dag: ImportDAG, host: str, consumer: str) -> bool:
    """Check whether adding `import <host>` to `consumer` respects repository package layering."""
    if host == consumer or dag.reaches(host, consumer):
        return True
    if dag.reaches(consumer, host):
        return False
    pkg_h = dag.pkg_map[host]
    pkg_c = dag.pkg_map[consumer]
    if not pkg_h or pkg_h == pkg_c or pkg_c.startswith(pkg_h + "."):
        return True
    return pkg_h in dag.imported_packages[consumer]


@dataclass(frozen=True)
class PlacementOption:
    host_module: str
    is_synthesized_module: bool
    is_zero_edge_lca: bool
    new_consumer_imports: tuple[str, ...]        # consumers receiving `import <host_module>`
    synthesized_imports: tuple[str, ...]         # internal + external imports if `is_synthesized_module`
    hoisted_lemma_name: str
    hoisted_fqn: str
    estimated_token_savings: int
    import_token_cost: int
    hoist_token_cost: int
    call_token_cost: int


def _fresh_across_modules(
    base: str,
    modules: Iterable[str],
    contexts: dict[str, ModuleContext],
    deleting_private: set[tuple[str, str]] | frozenset[tuple[str, str]] = frozenset(),
) -> str:
    taken: set[str] = set()
    for m in modules:
        ctx = contexts.get(m)
        if ctx is not None:
            for s in ctx.defined_symbols:
                if (m, s.short_name) not in deleting_private:
                    taken.add(s.short_name)
            for dn in ctx.lean_file.names():
                if (m, dn) not in deleting_private:
                    taken.add(dn)
    cand = base if base and base[0].isalpha() else f"shared_{base}"
    if cand not in taken:
        return cand
    k = 2
    while f"{cand}_{k}" in taken:
        k += 1
    return f"{cand}_{k}"


def _delegation_rhs(d: Decl, ref_name: str) -> str:
    binders, _ = d.binders_and_type()
    if not binders:
        return f" {ref_name}"
    args: list[str] = []
    for b in binders:
        if b.kind == "[" and not b.names:
            args.append("_")
        else:
            for nm in b.names:
                args.append("_" if nm == "_" else nm)
    if not args:
        return f" {ref_name}"
    return f" @{ref_name} " + " ".join(args)


def _estimate_placement_savings(
    cluster: CrossFileCloneCluster,
    host_mod: str,
    is_synth: bool,
    new_consumer_imports: tuple[str, ...],
    synth_imports: tuple[str, ...],
    lemma_name: str,
    contexts: dict[str, ModuleContext],
    protect_public: bool,
    synth_already_exists: bool = False,
) -> tuple[int, int, int, int]:
    """Compute `(net_savings, hoist_cost, total_call_cost, import_cost)` in exact `tokens()` units."""
    target_ns = cluster.target_namespace
    fqn = f"{target_ns}.{lemma_name}" if target_ns else lemma_name

    # 1. Import & module header cost
    import_cost = 2 * len(new_consumer_imports)
    if is_synth and not synth_already_exists:
        import_cost += 2 * len(synth_imports)
        for op_ln in cluster.common_open_lines:
            import_cost += len(tokens(op_ln))
        if cluster.requires_noncomputable:
            import_cost += 2  # `noncomputable section`
        if target_ns:
            import_cost += 4  # `namespace X` + `end X`

    # 2. Hoisted declaration cost
    host_has_occ = (
        (not is_synth)
        and cluster.kind == "decl_clone"
        and any(occ.module == host_mod for occ in cluster.occurrences)
    )
    hoist_decl_toks = len(
        tokens(f"{cluster.hoisted_keyword} {lemma_name}{cluster.hoisted_signature}:={cluster.hoisted_body}")
    )
    if not is_synth and not host_has_occ:
        h_ctx = contexts.get(host_mod)
        if target_ns and h_ctx is not None and h_ctx.primary_namespace != target_ns:
            if target_ns not in h_ctx.decl_namespaces.values():
                hoist_decl_toks += 4  # `namespace <target_ns> ... end <target_ns>`

    hoist_cost = 0 if host_has_occ else hoist_decl_toks

    # 3. Sum of original tokens vs. post-rewrite call-site tokens
    orig_total = 0
    call_total = 0
    consumed_host_primary = False

    for occ in cluster.occurrences:
        orig_total += occ.token_cost
        c_ctx = contexts.get(occ.module)
        use_short = (
            c_ctx.can_use_unqualified(target_ns, lemma_name, occ.decl_name, ignoring_short_names=({occ.decl_name} if (cluster.kind == "decl_clone" and ((not protect_public) or occ.is_private_decl)) else frozenset()))
            if (c_ctx is not None and not host_has_occ)
            else (occ.namespace == target_ns or not target_ns)
        )
        ref = lemma_name if use_short else fqn

        if cluster.kind == "decl_clone":
            if host_has_occ and occ.module == host_mod and not consumed_host_primary:
                consumed_host_primary = True
                # Kept in place in host (minus `private` keyword if it was private)
                call_total += occ.token_cost - (1 if occ.is_private_decl else 0)
            elif (not protect_public) or occ.is_private_decl:
                # Private duplicate deleted completely; existing intra-file call sites rename 1-for-1
                ref_delta = max(0, len(tokens(ref)) - 1)
                d_uses = len(c_ctx.lean_file.users(occ.decl_name)) if c_ctx is not None else 1
                call_total += ref_delta * max(1, d_uses)
            else:
                # Public declaration under `protect_public=True`: keep signature, delegate body
                d_obj = c_ctx.lean_file.get(occ.decl_name) if c_ctx is not None else None
                if d_obj is not None:
                    rhs = _delegation_rhs(d_obj, ref)
                    call_total += len(tokens(f"{d_obj.prefix}{d_obj.keyword} {d_obj.name}{d_obj.signature}:={rhs}"))
                else:
                    call_total += occ.token_cost
        else:
            # `have_clone` / `ac_have_clone`
            args = list(occ.var_order) + list(occ.hyp_names)
            call_expr = (f"@{ref} " + " ".join(args)).strip() if args else ref
            lhs = "have" if (not occ.have_name or occ.have_name == "this") else f"have {occ.have_name}"
            if not occ.needs_ac_bridge:
                call_total += len(tokens(f"{lhs} := {call_expr}"))
            else:
                # `have h : T := by simpa only [...] using @ref args`
                d_obj = c_ctx.lean_file.get(occ.decl_name) if c_ctx is not None else None
                h_type_toks = 6
                if d_obj is not None and d_obj.tactic_lines() is not None and occ.have_index is not None:
                    hs = parse_haves(d_obj.tactic_lines() or [])
                    if occ.have_index < len(hs):
                        h_type_toks = len(tokens(hs[occ.have_index].type))
                call_total += len(tokens(f"{lhs} : := by {AC_SIMP} {call_expr}")) + h_type_toks

    net_savings = orig_total - (hoist_cost + call_total + import_cost)
    return net_savings, hoist_cost, call_total, import_cost


def solve_cycle_free_placement(
    cluster: CrossFileCloneCluster,
    dag: ImportDAG,
    contexts: dict[str, ModuleContext],
    frozen_modules: set[str] | frozenset[str] = frozenset(),
    protect_public: bool = True,
    respect_layering: bool = True,
    allow_new_imports_to_existing: bool = True,
    allow_synthesize_module: bool = True,
    enforce_external_imports: bool = True,
    synthesized_module_name: str | None = None,
    existing_synthesized_modules: set[str] | frozenset[str] = frozenset(),
) -> list[PlacementOption]:
    """Solve for all cycle-free host placements (existing DAG nodes & synthesized `SharedLemmas`),
    ranked by exact net corpus token savings `Delta E > 0`.
    """
    if cluster.has_local_blocker:
        return []

    consumers = cluster.consumer_modules
    if len(consumers) < 2:
        return []

    deps = cluster.symbol_dependencies
    req_ext = frozenset(cluster.common_external_imports)
    lca_set = frozenset(dag.lowest_common_ancestors(consumers))
    options: list[PlacementOption] = []
    consumers_mask = dag.modules_to_mask(consumers)

    # Bitset prune candidate hosts satisfying `forall d in D(T), d <=_G H`
    all_mask = (1 << len(dag.nodes)) - 1
    if deps:
        dep_feasible_mask = dag.desc_mask[deps[0]]
        for dep in deps[1:]:
            dep_feasible_mask &= dag.desc_mask[dep]
    else:
        dep_feasible_mask = all_mask

    # Any host reaching >= 1 consumer lies in `union_anc_mask` (saves >= 1 import edge!).
    # Hosts outside `union_anc_mask` reach 0 consumers (need all |consumers| imports); at most
    # one in-namespace and one general representative per consumer package can ever be non-dominated.
    if len(dag.nodes) <= 64:
        candidate_hosts = dag.mask_to_modules(dep_feasible_mask)
    else:
        union_anc_mask = 0
        for c in consumers:
            union_anc_mask |= dag.anc_mask[c]

        primary_mask = dep_feasible_mask & union_anc_mask
        candidate_hosts = dag.mask_to_modules(primary_mask)

        outside_mask = dep_feasible_mask & ~union_anc_mask
        if outside_mask:
            cons_pkgs = {dag.pkg_map[c] for c in consumers}
            picked_ns = False
            picked_any = False
            for idx_h in range(len(dag.nodes) - 1, -1, -1):
                if not ((outside_mask >> idx_h) & 1):
                    continue
                hm = dag.nodes[idx_h]
                if hm in frozen_modules:
                    continue
                pkg_h = dag.pkg_map[hm]
                if respect_layering and pkg_h and not any(
                    cp == pkg_h or cp.startswith(pkg_h + ".") for cp in cons_pkgs
                ):
                    continue
                has_tns = (contexts[hm].primary_namespace == cluster.target_namespace)
                if has_tns and not picked_ns:
                    candidate_hosts.append(hm)
                    picked_ns = True
                elif not picked_any:
                    candidate_hosts.append(hm)
                    picked_any = True
                if picked_ns and picked_any:
                    break

    pub_fqns_cache: dict[str, frozenset[str]] = {}

    def _pub_fqns(m: str) -> frozenset[str]:
        res = pub_fqns_cache.get(m)
        if res is None:
            res = frozenset(s.fqn for s in contexts[m].defined_symbols if not s.is_private)
            pub_fqns_cache[m] = res
        return res

    # 1. Evaluate every dependency-feasible existing candidate host `H in V \ frozen_modules`
    for h in candidate_hosts:
        if h in frozen_modules:
            continue
        h_bit = 1 << dag.idx[h]
        # O(1) bitset cycle check: no consumer `c != h` may reach `h`
        if dag.anc_mask[h] & (consumers_mask & ~h_bit):
            continue
        missing_mask = consumers_mask & ~dag.desc_mask[h]
        if missing_mask and not allow_new_imports_to_existing:
            continue
        if missing_mask and respect_layering:
            pkg_h = dag.pkg_map[h]
            if pkg_h and not all(
                pkg_h == dag.pkg_map[c]
                or dag.pkg_map[c].startswith(pkg_h + ".")
                or (pkg_h in dag.imported_packages[c])
                for c in consumers
                if not ((dag.desc_mask[h] >> dag.idx[c]) & 1)
            ):
                continue
        if enforce_external_imports and req_ext and not (req_ext <= dag.transitive_external_imports[h]):
            continue

        missing = tuple(dag.mask_to_modules(missing_mask)) if missing_mask else ()
        if missing:
            fqn_collision = False
            for c in missing:
                newly_mask = dag.anc_mask[h] & ~dag.anc_mask[c]
                c_pubs = _pub_fqns(c)
                if c_pubs and any(_pub_fqns(u) & c_pubs for u in dag.mask_to_modules(newly_mask)):
                    fqn_collision = True
                    break
            if fqn_collision:
                continue

        deleting_priv = frozenset(
            (occ.module, occ.decl_name)
            for occ in cluster.occurrences
            if cluster.kind == "decl_clone"
            and occ.module != h
            and ((not protect_public) or occ.is_private_decl)
        )

        # Determine hoisted lemma name in `h`
        host_occ = next(
            (occ for occ in cluster.occurrences if occ.module == h and cluster.kind == "decl_clone"),
            None,
        )
        if host_occ is not None:
            lemma_name = host_occ.decl_name
            t_ns = host_occ.namespace
            cand_fqn = f"{t_ns}.{lemma_name}" if t_ns else lemma_name
            # If any other consumer keeps a public declaration with this exact FQN, cannot reuse `host_occ` directly
            if any(
                occ.module != h
                and protect_public
                and not occ.is_private_decl
                and (f"{occ.namespace}.{occ.decl_name}" if occ.namespace else occ.decl_name) == cand_fqn
                for occ in cluster.occurrences
            ):
                continue
        else:
            lemma_name = _fresh_across_modules(
                cluster.suggested_name, [h, *consumers], contexts, deleting_private=deleting_priv
            )
            t_ns = cluster.target_namespace

        fqn = f"{t_ns}.{lemma_name}" if t_ns else lemma_name
        net_sav, h_cost, c_cost, imp_cost = _estimate_placement_savings(
            cluster=cluster,
            host_mod=h,
            is_synth=False,
            new_consumer_imports=missing,
            synth_imports=(),
            lemma_name=lemma_name,
            contexts=contexts,
            protect_public=protect_public,
        )
        if net_sav > 0:
            options.append(
                PlacementOption(
                    host_module=h,
                    is_synthesized_module=False,
                    is_zero_edge_lca=(len(missing) == 0 and h in lca_set),
                    new_consumer_imports=missing,
                    synthesized_imports=(),
                    hoisted_lemma_name=lemma_name,
                    hoisted_fqn=fqn,
                    estimated_token_savings=net_sav,
                    import_token_cost=imp_cost,
                    hoist_token_cost=h_cost,
                    call_token_cost=c_cost,
                )
            )

    # 2. Evaluate synthesizing a minimal shared leaf/intermediate `SharedLemmas` module
    if allow_synthesize_module:
        if synthesized_module_name:
            synth_mod = synthesized_module_name
        else:
            pkg_pfx = common_package_prefix(consumers)
            base_synth = f"{pkg_pfx}.SharedLemmas" if pkg_pfx else "SharedLemmas"
            synth_mod = base_synth
            k_s = 2
            while synth_mod in dag.idx and synth_mod not in existing_synthesized_modules:
                synth_mod = f"{base_synth}{k_s}"
                k_s += 1

        # Cycle check: no dependency `d in deps` may be a descendant of any consumer `c in consumers`
        if not any(dag.reaches(c, dep) for c in consumers for dep in deps):
            int_cover = dag.minimal_import_cover(deps)
            covered_ext: set[str] = set()
            for dm in int_cover:
                covered_ext |= dag.transitive_external_imports[dm]
            rem_ext = sorted(req_ext - covered_ext)
            synth_imps = tuple([*rem_ext, *int_cover])

            synth_exists = synth_mod in existing_synthesized_modules and synth_mod in dag.idx
            if synth_exists:
                missing_c = tuple(c for c in consumers if not dag.reaches(synth_mod, c))
            else:
                missing_c = consumers

            deleting_priv_s = frozenset(
                (occ.module, occ.decl_name)
                for occ in cluster.occurrences
                if cluster.kind == "decl_clone" and ((not protect_public) or occ.is_private_decl)
            )
            lemma_name = _fresh_across_modules(
                cluster.suggested_name,
                ([synth_mod, *consumers] if synth_exists else list(consumers)),
                contexts,
                deleting_private=deleting_priv_s,
            )
            t_ns = cluster.target_namespace
            fqn = f"{t_ns}.{lemma_name}" if t_ns else lemma_name
            net_sav, h_cost, c_cost, imp_cost = _estimate_placement_savings(
                cluster=cluster,
                host_mod=synth_mod,
                is_synth=True,
                new_consumer_imports=missing_c,
                synth_imports=synth_imps,
                lemma_name=lemma_name,
                contexts=contexts,
                protect_public=protect_public,
                synth_already_exists=synth_exists,
            )
            if net_sav > 0:
                options.append(
                    PlacementOption(
                        host_module=synth_mod,
                        is_synthesized_module=True,
                        is_zero_edge_lca=False,
                        new_consumer_imports=missing_c,
                        synthesized_imports=synth_imps,
                        hoisted_lemma_name=lemma_name,
                        hoisted_fqn=fqn,
                        estimated_token_savings=net_sav,
                        import_token_cost=imp_cost,
                        hoist_token_cost=h_cost,
                        call_token_cost=c_cost,
                    )
                )

    # Rank strictly by estimated net corpus token savings, breaking ties by:
    # 1) zero-edge existing LCA, 2) existing module over synthesized, 3) deepest DAG depth (most specific LCA)
    options.sort(
        key=lambda opt: (
            -opt.estimated_token_savings,
            0 if len(opt.new_consumer_imports) == 0 and not opt.is_synthesized_module else 1,
            0 if opt.is_zero_edge_lca else 1,
            0 if not opt.is_synthesized_module else 1,
            -dag.depths.get(opt.host_module, -1),
            opt.host_module,
        )
    )
    return options


# ---------------------------------------------------------------------------
# Source Rewriting & Safe Multi-File Transactional Verifier
# ---------------------------------------------------------------------------


def add_import_to_source(src: str, target_module: str) -> str:
    """Insert `import <target_module>` cleanly into `src`'s header if not already directly imported."""
    parsed = parse_lean_imports(src)
    if target_module in parsed.all_imports:
        return src

    lines = src.splitlines(keepends=True)
    last_import_idx = -1
    prelude_idx = -1
    in_block = 0

    for idx_l, raw_ln in enumerate(lines):
        clean_ln = strip_comments(raw_ln).strip() if in_block == 0 else ""
        # Track block comments conservatively
        i = 0
        while i < len(raw_ln):
            if in_block > 0:
                if raw_ln[i : i + 2] == "/-":
                    in_block += 1
                    i += 2
                elif raw_ln[i : i + 2] == "-/":
                    in_block -= 1
                    i += 2
                else:
                    i += 1
            else:
                if raw_ln[i : i + 2] == "--":
                    break
                if raw_ln[i : i + 2] == "/-":
                    in_block += 1
                    i += 2
                else:
                    i += 1
        if not clean_ln:
            continue
        if clean_ln == "prelude":
            prelude_idx = idx_l
            continue
        if IMPORT_LINE_RE.match(clean_ln):
            last_import_idx = idx_l
            continue
        break

    imp_line = f"import {target_module}\n"
    if last_import_idx >= 0:
        if not lines[last_import_idx].endswith("\n"):
            lines[last_import_idx] += "\n"
        lines.insert(last_import_idx + 1, imp_line)
        return "".join(lines)
    if prelude_idx >= 0:
        if not lines[prelude_idx].endswith("\n"):
            lines[prelude_idx] += "\n"
        lines.insert(prelude_idx + 1, imp_line)
        return "".join(lines)
    return imp_line + ("\n" if src and not src.startswith("import ") else "") + src


def insert_decl_into_host_source(
    host_src: str,
    decl: Decl,
    target_namespace: str,
    requires_noncomputable: bool = False,
) -> str:
    """Insert `decl` into `host_src` inside `target_namespace` (before its closing `end`, or wrapped)."""
    ctx = scan_module_context("<host>", host_src)
    decl_to_emit = copy.deepcopy(decl)
    if requires_noncomputable and not ctx.has_noncomputable_section and "noncomputable" not in decl_to_emit.prefix:
        decl_to_emit.prefix = decl_to_emit.prefix + "noncomputable "
    rendered_decl = decl_to_emit.render().strip("\n") + "\n\n"

    if not target_namespace:
        base = host_src.rstrip("\n")
        return (base + "\n\n" if base else "") + rendered_decl.rstrip("\n") + "\n"

    # Scan line-by-line to find the last position in `host_src` where `active_ns == target_namespace`
    lines = host_src.splitlines(keepends=True)
    clean_lines = strip_comments(host_src).splitlines()
    frames: list[tuple[str, str]] = []
    insert_before_line: int | None = None
    currently_in_target = False

    def active_ns() -> str:
        return ".".join(nm for k, nm in frames if k == "ns" and nm)

    for idx_l, cln in enumerate(clean_lines):
        st = cln.strip()
        m_ns = NAMESPACE_CMD_RE.match(st)
        if m_ns:
            sec_kw, sec_nm, ns_nm, end_nm = m_ns.groups()
            was_target = active_ns() == target_namespace
            if sec_kw:
                frames.append(("sec", sec_nm or ""))
            elif ns_nm:
                frames.append(("ns", ns_nm))
            else:
                if end_nm:
                    if frames and frames[-1][1] == end_nm:
                        frames.pop()
                    else:
                        for seg in reversed(end_nm.split(".")):
                            if frames and frames[-1][1] == seg:
                                frames.pop()
                elif frames:
                    frames.pop()
            now_target = active_ns() == target_namespace
            if was_target and not now_target:
                insert_before_line = idx_l
            currently_in_target = now_target

    if currently_in_target:
        # Namespace remained open to EOF
        base = host_src.rstrip("\n")
        return base + "\n\n" + rendered_decl.rstrip("\n") + "\n"

    if insert_before_line is not None:
        before = "".join(lines[:insert_before_line]).rstrip("\n")
        after = "".join(lines[insert_before_line:])
        return before + "\n\n" + rendered_decl + after

    # Target namespace did not exist in `host_src`: append an isolated namespace block at EOF
    base = host_src.rstrip("\n")
    block = f"namespace {target_namespace}\n\n{rendered_decl.rstrip()}\n\nend {target_namespace}\n"
    return (base + "\n\n" if base else "") + block


def synthesize_shared_module_source(
    imports: Sequence[str],
    open_lines: Sequence[str],
    requires_noncomputable: bool,
    target_namespace: str,
    first_decl: Decl,
) -> str:
    """Create a minimal, clean Lean 4 `SharedLemmas` module source."""
    parts: list[str] = []
    if imports:
        parts.append("\n".join(f"import {imp}" for imp in imports))
    if open_lines:
        parts.append("\n".join(open_lines))
    if requires_noncomputable:
        parts.append("noncomputable section")
    decl_txt = first_decl.render().strip("\n")
    if target_namespace:
        parts.append(f"namespace {target_namespace}\n\n{decl_txt}\n\nend {target_namespace}")
    else:
        parts.append(decl_txt)
    return "\n\n".join(parts) + "\n"


def corpus_token_count(module_sources: dict[str, str]) -> int:
    return sum(len(tokens(src)) for src in module_sources.values())


def corpus_line_count(module_sources: dict[str, str]) -> int:
    return sum(len(src.splitlines()) for src in module_sources.values())


def corpus_description_energy(module_sources: dict[str, str], cfg: Config | None = None) -> float:
    cfg = cfg or Config()
    return sum(energy(LeanFile.parse(src), cfg).total for src in module_sources.values())


def corpus_lzma_bytes(module_sources: dict[str, str]) -> tuple[int, int]:
    """Return `(sum_per_file_lzma_bytes, joint_corpus_lzma_bytes)`."""
    per_file = sum(compressed_energy(LeanFile.parse(src)) for src in module_sources.values())
    norm_blobs = [
        f"-- {mod}\n" + normalize_ws(src)
        for mod, src in sorted(module_sources.items())
    ]
    joint = len(lzma.compress("\n".join(norm_blobs).encode("utf-8"))) if norm_blobs else 0
    return per_file, joint


MultiFileKernelVerifier = Callable[
    [dict[str, str], dict[str, str], set[str]],
    tuple[bool, str],
]


@dataclass
class TransactionOutcome:
    committed: bool
    sources: dict[str, str]
    reason: str
    cluster_id: str
    host_module: str = ""
    is_synthesized_module: bool = False
    hoisted_fqn: str = ""
    saved_tokens: int = 0
    saved_lines: int = 0
    saved_energy: float = 0.0
    saved_file_lzma_bytes: int = 0
    saved_joint_lzma_bytes: int = 0
    dual_oracle_report: DualOracleVerificationReport | None = None


def materialize_hoist_candidate(
    module_sources: dict[str, str],
    cluster: CrossFileCloneCluster,
    placement: PlacementOption,
    protect_public: bool = True,
) -> tuple[dict[str, str], set[str]]:
    """Produce candidate rewritten `module_sources` and `touched_modules` without mutating input."""
    cand = dict(module_sources)
    touched: set[str] = {placement.host_module}
    contexts = {
        m: scan_module_context(m, cand[m])
        for m in ({placement.host_module, *cluster.consumer_modules} & set(cand))
    }

    hoist_decl = Decl(
        prefix="",
        keyword=cluster.hoisted_keyword,
        name=placement.hoisted_lemma_name,
        signature=cluster.hoisted_signature,
        body=cluster.hoisted_body,
        trail="\n\n",
    )

    host_consumed_occ = False
    if placement.is_synthesized_module and placement.host_module not in cand:
        cand[placement.host_module] = synthesize_shared_module_source(
            imports=placement.synthesized_imports,
            open_lines=cluster.common_open_lines,
            requires_noncomputable=cluster.requires_noncomputable,
            target_namespace=cluster.target_namespace,
            first_decl=hoist_decl,
        )
    elif (
        not placement.is_synthesized_module
        and cluster.kind == "decl_clone"
        and any(occ.module == placement.host_module for occ in cluster.occurrences)
    ):
        # Promote existing declaration in `host_module` to non-private in place!
        lf_h = contexts[placement.host_module].lean_file.clone()
        host_occ = next(occ for occ in cluster.occurrences if occ.module == placement.host_module)
        d_h = lf_h.get(host_occ.decl_name)
        if d_h is not None and _decl_is_private(d_h):
            d_h.prefix = re.sub(r"\bprivate\s+", "", d_h.prefix, count=1)
        cand[placement.host_module] = lf_h.render()
        host_consumed_occ = True
    else:
        if placement.is_synthesized_module and placement.host_module in cand:
            # Ensure any new imports required by subsequent hoists into the same SharedLemmas are present
            cur_s = cand[placement.host_module]
            for imp in placement.synthesized_imports:
                cur_s = add_import_to_source(cur_s, imp)
            cand[placement.host_module] = insert_decl_into_host_source(
                cur_s,
                hoist_decl,
                cluster.target_namespace,
                requires_noncomputable=cluster.requires_noncomputable,
            )
        else:
            cand[placement.host_module] = insert_decl_into_host_source(
                cand[placement.host_module],
                hoist_decl,
                cluster.target_namespace,
                requires_noncomputable=cluster.requires_noncomputable,
            )

    # Group occurrences by consumer module so multi-occurrence edits in one file compose cleanly
    by_mod: dict[str, list[CloneOccurrence]] = collections.defaultdict(list)
    for occ in cluster.occurrences:
        by_mod[occ.module].append(occ)

    target_ns = placement.hoisted_fqn[: -(len(placement.hoisted_lemma_name) + 1)] if "." in placement.hoisted_fqn else ""

    for mod, mod_occs in by_mod.items():
        src_m = cand[mod]
        if mod in placement.new_consumer_imports and mod != placement.host_module:
            src_m = add_import_to_source(src_m, placement.host_module)
            touched.add(mod)

        ctx_m = scan_module_context(mod, src_m)
        lf_m = ctx_m.lean_file.clone()

        if cluster.kind == "decl_clone":
            for occ in mod_occs:
                if host_consumed_occ and mod == placement.host_module and occ.decl_name == placement.hoisted_lemma_name:
                    continue
                touched.add(mod)
                use_short = ctx_m.can_use_unqualified(target_ns, placement.hoisted_lemma_name, occ.decl_name, ignoring_short_names=({occ.decl_name} if ((not protect_public) or occ.is_private_decl) else frozenset()))
                ref = placement.hoisted_lemma_name if use_short else placement.hoisted_fqn
                d_c = lf_m.get(occ.decl_name)
                if d_c is None:
                    continue
                if (not protect_public) or occ.is_private_decl:
                    # Delete private duplicate declaration and rename references inside `lf_m`
                    lf_m.chunks.pop(lf_m.index(occ.decl_name))
                    if occ.decl_name != ref:
                        for idx_c, ch in enumerate(lf_m.chunks):
                            if isinstance(ch, Decl):
                                if mentions(ch.signature + " " + ch.body, occ.decl_name):
                                    ch.signature = rename(ch.signature, occ.decl_name, ref)
                                    ch.body = rename(ch.body, occ.decl_name, ref)
                            elif mentions(ch, occ.decl_name):
                                lf_m.chunks[idx_c] = rename(ch, occ.decl_name, ref)
                else:
                    # `protect_public=True` on public theorem: preserve exact signature, delegate proof body
                    d_c.set_body(_delegation_rhs(d_c, ref))
        else:
            # `have_clone` / `ac_have_clone`: rewrite haves within each declaration from bottom to top
            by_decl: dict[str, list[CloneOccurrence]] = collections.defaultdict(list)
            for occ in mod_occs:
                by_decl[occ.decl_name].append(occ)
            for d_name, d_occs in by_decl.items():
                d_c = lf_m.get(d_name)
                if d_c is None:
                    continue
                lines = d_c.tactic_lines()
                if lines is None:
                    continue
                haves = parse_haves(lines)
                use_short = ctx_m.can_use_unqualified(target_ns, placement.hoisted_lemma_name, d_name)
                ref = placement.hoisted_lemma_name if use_short else placement.hoisted_fqn
                new_lines = list(lines)
                for occ in sorted(d_occs, key=lambda o: -(o.have_index or 0)):
                    if occ.have_index is None or occ.have_index >= len(haves):
                        continue
                    h_obj = haves[occ.have_index]
                    args = [*occ.var_order, *occ.hyp_names]
                    call_expr = (f"@{ref} " + " ".join(args)).strip() if args else ref
                    lhs = "have" if h_obj.anonymous else f"have {h_obj.name}"
                    pad = " " * h_obj.indent
                    if not occ.needs_ac_bridge:
                        repl = [f"{pad}{lhs} := {call_expr}"]
                    else:
                        has_mathlib_ext = any(
                            imp == "Mathlib" or imp.startswith("Mathlib.")
                            for imp in cluster.common_external_imports
                        )
                        bridge_tac = (
                            AC_SIMP
                            if has_mathlib_ext
                            else "simpa only [Nat.mul_comm, Nat.mul_assoc, Nat.mul_left_comm, Nat.add_comm, Nat.add_assoc, Nat.add_left_comm] using"
                        )
                        repl = [f"{pad}{lhs} : {h_obj.type} := by {bridge_tac} {call_expr}"]
                    new_lines[h_obj.start : h_obj.end] = repl
                    touched.add(mod)
                d_c.set_tactic_lines(new_lines)

        cand[mod] = lf_m.render()

    return cand, touched


def verify_public_abi_and_syntax_invariants(
    before_sources: dict[str, str],
    after_sources: dict[str, str],
    protect_public: bool = True,
    forbidden: Sequence[str] | None = None,
    frozen_modules: set[str] | frozenset[str] = frozenset(),
) -> str | None:
    """Return `None` if all syntactic, `protect_public`, frozen-module, and forbidden-token invariants hold."""
    cfg = Config()
    forb = set(forbidden if forbidden is not None else cfg.forbidden)

    for fm in frozen_modules:
        if fm in before_sources and after_sources.get(fm) != before_sources[fm]:
            return f"frozen module {fm!r} was modified"

    for mod, src_after in after_sources.items():
        lf_after = LeanFile.parse(src_after)
        if lf_after.render() != src_after:
            return f"round-trip parse failure on {mod!r}"
        for d in lf_after.decls():
            text = strip_comments(d.prefix + " " + d.signature + " " + d.body)
            for bad in forb:
                if ident_re(bad).search(text):
                    return f"forbidden token {bad!r} in {mod}:{d.name}"

    for mod, src_before in before_sources.items():
        if mod not in after_sources:
            return f"original module {mod!r} was deleted"
        if not protect_public:
            continue
        ctx_b = scan_module_context(mod, src_before)
        ctx_a = scan_module_context(mod, after_sources[mod])
        after_decls = {d.name: d for d in ctx_a.lean_file.decls()}
        for d0 in ctx_b.lean_file.decls():
            if not _decl_is_private(d0):
                d1 = after_decls.get(d0.name)
                if d1 is None:
                    return f"public declaration {mod}:{d0.name} removed under protect_public=True"
                if _decl_is_private(d1):
                    return f"public declaration {mod}:{d0.name} made private under protect_public=True"
                if d0.statement_key() != d1.statement_key():
                    return f"public declaration {mod}:{d0.name} signature changed"
                if ctx_b.fqn_of(d0.name) != ctx_a.fqn_of(d1.name):
                    return f"public declaration {mod}:{d0.name} namespace changed"
        # Also verify non-theorem public symbols (`def`, `abbrev`, `structure`, `inductive`, `class`) untouched
        pub_non_thm_b = [(s.kind, s.fqn) for s in ctx_b.defined_symbols if not s.is_private and s.kind not in ("theorem", "lemma")]
        pub_non_thm_a = [(s.kind, s.fqn) for s in ctx_a.defined_symbols if not s.is_private and s.kind not in ("theorem", "lemma")]
        if pub_non_thm_b != pub_non_thm_a:
            return f"non-theorem public definitions altered in {mod!r}"

    return None


def apply_hoist_transaction(
    module_sources: dict[str, str],
    cluster: CrossFileCloneCluster,
    placement: PlacementOption,
    verifier: MultiFileKernelVerifier | None = None,
    protect_public: bool = True,
    frozen_modules: set[str] | frozenset[str] = frozenset(),
    require_strict_token_drop: bool = True,
    require_strict_byte_drop: bool = False,
    cfg: Config | None = None,
    workspace_dir: Path | None = None,
) -> TransactionOutcome:
    """Apply a single cross-file hoist transactionally with full Dual-Oracle + Lean kernel rollback."""
    snapshot = dict(module_sources)
    disk_backup: dict[Path, bytes | None] = {}

    try:
        cand_sources, touched = materialize_hoist_candidate(
            snapshot, cluster, placement, protect_public=protect_public
        )
    except Exception as exc:
        return TransactionOutcome(
            committed=False,
            sources=snapshot,
            reason=f"materialization error: {exc}",
            cluster_id=cluster.cluster_id,
        )

    # Gate 1: Public ABI, round-trip, frozen modules, and forbidden tokens
    inv_err = verify_public_abi_and_syntax_invariants(
        snapshot,
        cand_sources,
        protect_public=protect_public,
        frozen_modules=frozen_modules,
    )
    if inv_err is not None:
        return TransactionOutcome(
            committed=False,
            sources=snapshot,
            reason=f"invariant failure: {inv_err}",
            cluster_id=cluster.cluster_id,
        )

    # Gate 2: Universal Dual-Oracle DAG Verification (bitset ImportDAG + brute-force ReferenceImportDAGOracle)
    try:
        _dag_after, oracle_after, dual_rep = verify_dual_oracle(
            cand_sources, lca_queries=[cluster.consumer_modules]
        )
    except (ImportCycleError, DualOracleDisagreementError) as exc:
        return TransactionOutcome(
            committed=False,
            sources=snapshot,
            reason=f"dual-oracle DAG rejection: {exc}",
            cluster_id=cluster.cluster_id,
        )

    ok_place, place_msg = oracle_after.verify_placement(
        host=placement.host_module,
        consumers=cluster.consumer_modules,
        dependencies=cluster.symbol_dependencies,
    )
    if not ok_place:
        return TransactionOutcome(
            committed=False,
            sources=snapshot,
            reason=f"reference placement oracle rejected: {place_msg}",
            cluster_id=cluster.cluster_id,
        )

    # Gate 3: Strict Net Corpus Token / Energy / Byte Delta
    tok_before = corpus_token_count(snapshot)
    tok_after = corpus_token_count(cand_sources)
    saved_toks = tok_before - tok_after
    if require_strict_token_drop and saved_toks <= 0:
        return TransactionOutcome(
            committed=False,
            sources=snapshot,
            reason=f"non-negative corpus token delta (saved_tokens={saved_toks})",
            cluster_id=cluster.cluster_id,
        )

    raw_bytes_before = sum(len(s.encode("utf-8")) for s in snapshot.values())
    raw_bytes_after = sum(len(s.encode("utf-8")) for s in cand_sources.values())
    if require_strict_byte_drop and raw_bytes_after >= raw_bytes_before:
        return TransactionOutcome(
            committed=False,
            sources=snapshot,
            reason=f"non-negative corpus byte delta ({raw_bytes_after - raw_bytes_before} B)",
            cluster_id=cluster.cluster_id,
        )

    # Optional on-disk staging with atomic rollback if `workspace_dir` is supplied
    if workspace_dir is not None:
        ws = Path(workspace_dir)
        for mod in touched:
            p = ws.joinpath(*mod.split("."))
            lean_p = p.with_suffix(".lean")
            disk_backup[lean_p] = lean_p.read_bytes() if lean_p.exists() else None
            lean_p.parent.mkdir(parents=True, exist_ok=True)
            lean_p.write_text(cand_sources[mod], encoding="utf-8")

    # Gate 4: Multi-File Lean 4 Kernel + `#print axioms` Invariance Verification
    if verifier is not None:
        try:
            ok_kern, kern_msg = verifier(snapshot, cand_sources, touched)
        except Exception as exc:
            ok_kern, kern_msg = False, f"verifier exception: {exc}"
        if not ok_kern:
            # Atomic on-disk rollback
            for path_p, orig_bytes in disk_backup.items():
                if orig_bytes is None:
                    path_p.unlink(missing_ok=True)
                else:
                    path_p.write_bytes(orig_bytes)
            return TransactionOutcome(
                committed=False,
                sources=snapshot,
                reason=f"kernel/axiom verification rejected: {kern_msg}",
                cluster_id=cluster.cluster_id,
            )

    cfg_eval = cfg or Config()
    e_before = corpus_description_energy(snapshot, cfg_eval)
    e_after = corpus_description_energy(cand_sources, cfg_eval)
    f_lz0, j_lz0 = corpus_lzma_bytes(snapshot)
    f_lz1, j_lz1 = corpus_lzma_bytes(cand_sources)

    return TransactionOutcome(
        committed=True,
        sources=cand_sources,
        reason="committed",
        cluster_id=cluster.cluster_id,
        host_module=placement.host_module,
        is_synthesized_module=placement.is_synthesized_module,
        hoisted_fqn=placement.hoisted_fqn,
        saved_tokens=saved_toks,
        saved_lines=corpus_line_count(snapshot) - corpus_line_count(cand_sources),
        saved_energy=round(e_before - e_after, 4),
        saved_file_lzma_bytes=f_lz0 - f_lz1,
        saved_joint_lzma_bytes=j_lz0 - j_lz1,
        dual_oracle_report=dual_rep,
    )


@dataclass
class CrossFileCompactionSummary:
    sources: dict[str, str]
    committed_outcomes: list[TransactionOutcome] = field(default_factory=list)
    rejected_outcomes: list[TransactionOutcome] = field(default_factory=list)
    total_saved_tokens: int = 0
    total_saved_lines: int = 0
    total_saved_energy: float = 0.0
    total_saved_file_lzma_bytes: int = 0
    total_saved_joint_lzma_bytes: int = 0
    synthesized_modules: list[str] = field(default_factory=list)
    final_dual_oracle_report: DualOracleVerificationReport | None = None


def compact_repository_cross_file(
    module_sources: dict[str, str],
    verifier: MultiFileKernelVerifier | None = None,
    protect_public: bool = True,
    respect_layering: bool = True,
    allow_new_imports_to_existing: bool = True,
    allow_synthesize_module: bool = True,
    enforce_external_imports: bool = True,
    frozen_modules: set[str] | frozenset[str] = frozenset(),
    min_tokens: int = 12,
    max_hoists: int = 64,
    max_waves: int = 3,
    require_strict_byte_drop: bool = False,
    synthesized_module_name: str | None = None,
    workspace_dir: Path | None = None,
) -> CrossFileCompactionSummary:
    """Iteratively discover and transactionally hoist cross-file clones across waves."""
    cur_sources = dict(module_sources)
    cfg = Config()
    e0 = corpus_description_energy(cur_sources, cfg)
    tok0 = corpus_token_count(cur_sources)
    ln0 = corpus_line_count(cur_sources)
    flz0, jlz0 = corpus_lzma_bytes(cur_sources)

    committed: list[TransactionOutcome] = []
    rejected: list[TransactionOutcome] = []
    synth_mods: set[str] = set()
    tried_cluster_ids: set[str] = set()

    for _wave in range(max(max_waves, max_hoists)):
        if len(committed) >= max_hoists:
            break
        dag, _orc, _rep = verify_dual_oracle(cur_sources)
        contexts = {m: scan_module_context(m, cur_sources[m]) for m in dag.nodes}
        clusters = discover_cross_file_clones(
            cur_sources, dag=dag, contexts=contexts, min_tokens=min_tokens
        )
        progressed_in_wave = False
        for cl in clusters:
            if len(committed) >= max_hoists:
                break
            if cl.cluster_id in tried_cluster_ids or cl.has_local_blocker:
                continue
            # Avoid operating on stale module AST if a file in `cl` was already modified this wave
            options = solve_cycle_free_placement(
                cl,
                dag=dag,
                contexts=contexts,
                frozen_modules=frozen_modules,
                protect_public=protect_public,
                respect_layering=respect_layering,
                allow_new_imports_to_existing=allow_new_imports_to_existing,
                allow_synthesize_module=allow_synthesize_module,
                enforce_external_imports=enforce_external_imports,
                synthesized_module_name=synthesized_module_name,
                existing_synthesized_modules=synth_mods,
            )
            if not options:
                tried_cluster_ids.add(cl.cluster_id)
                continue

            # Try best feasible placement (and fallback placement if kernel rejects primary)
            accepted_this_cluster = False
            for opt in options[:2]:
                outcome = apply_hoist_transaction(
                    cur_sources,
                    cluster=cl,
                    placement=opt,
                    verifier=verifier,
                    protect_public=protect_public,
                    frozen_modules=frozen_modules,
                    require_strict_token_drop=True,
                    require_strict_byte_drop=require_strict_byte_drop,
                    cfg=cfg,
                    workspace_dir=workspace_dir,
                )
                if outcome.committed:
                    cur_sources = outcome.sources
                    committed.append(outcome)
                    if outcome.is_synthesized_module:
                        synth_mods.add(outcome.host_module)
                    progressed_in_wave = True
                    accepted_this_cluster = True
                    # Refresh DAG & contexts immediately after a committed transaction
                    dag, _orc, _rep = verify_dual_oracle(cur_sources)
                    contexts = {m: scan_module_context(m, cur_sources[m]) for m in dag.nodes}
                    break
                else:
                    rejected.append(outcome)

            if not accepted_this_cluster:
                tried_cluster_ids.add(cl.cluster_id)
            else:
                # Re-discover clusters cleanly in next wave or continue on untouched modules
                break

        if not progressed_in_wave:
            break

    _, _, final_rep = verify_dual_oracle(cur_sources)
    e1 = corpus_description_energy(cur_sources, cfg)
    tok1 = corpus_token_count(cur_sources)
    ln1 = corpus_line_count(cur_sources)
    flz1, jlz1 = corpus_lzma_bytes(cur_sources)

    return CrossFileCompactionSummary(
        sources=cur_sources,
        committed_outcomes=committed,
        rejected_outcomes=rejected,
        total_saved_tokens=tok0 - tok1,
        total_saved_lines=ln0 - ln1,
        total_saved_energy=round(e0 - e1, 4),
        total_saved_file_lzma_bytes=flz0 - flz1,
        total_saved_joint_lzma_bytes=jlz0 - jlz1,
        synthesized_modules=sorted(synth_mods),
        final_dual_oracle_report=final_rep,
    )


# ---------------------------------------------------------------------------
# Real Lean 4 Multi-File Kernel & `#print axioms` Verifier
# ---------------------------------------------------------------------------


def parse_print_axioms_output(stdout: str) -> dict[str, tuple[str, ...]]:
    """Parse Lean `#print axioms <fqn>` stdout (including 100-col wrapped outputs) into `{fqn: sorted_axioms}`."""
    axioms: dict[str, tuple[str, ...]] = {}
    for m_dep in AXIOM_DEPENDS_RE.finditer(stdout):
        fqn = m_dep.group(1).strip()
        ax_list = tuple(sorted(a.strip() for a in m_dep.group(2).split(",") if a.strip()))
        axioms[fqn] = ax_list
    for m_none in AXIOM_NONE_RE.finditer(stdout):
        axioms[m_none.group(1).strip()] = ()
    return axioms


class LeanMultiFileVerifier:
    """Real Lean 4 multi-file `.olean` compiler and `#print axioms` invariance oracle.

    Supports both:
    - Standalone Core Lean 4 multi-file repositories (`lake_project_dir=None`), and
    - Non-destructive Lake/Mathlib4 overlay builds (`lake_project_dir=Path(...)` + optional
      `prebuilt_lib_dir=Path(...)`), compiling under `nice -n 15` and `OMP_NUM_THREADS=2`
      without mutating the upstream Lake project!
    """

    def __init__(
        self,
        lake_project_dir: str | Path | None = None,
        prebuilt_lib_dir: str | Path | None = None,
        lean_options: Sequence[str] = (),
        timeout: float = 120.0,
        use_nice: bool = True,
    ):
        self.lake_project_dir = Path(lake_project_dir).resolve() if lake_project_dir else None
        self.prebuilt_lib_dir = Path(prebuilt_lib_dir).resolve() if prebuilt_lib_dir else None
        self.lean_options = tuple(lean_options)
        self.timeout = timeout
        self.nice_prefix = (
            [shutil.which("nice") or "/usr/bin/nice", "-n", "15"]
            if (use_nice and (shutil.which("nice") or Path("/usr/bin/nice").exists()))
            else []
        )
        self.env = {
            **os.environ,
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "VECLIB_MAXIMUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
        }
        self.lean_bin, self.base_lean_path = self._resolve_toolchain()
        self._baseline_axioms_cache: dict[tuple[tuple[str, str], ...], dict[str, tuple[str, ...]]] = {}
        self.last_axioms_before: dict[str, tuple[str, ...]] = {}
        self.last_axioms_after: dict[str, tuple[str, ...]] = {}

    def _resolve_toolchain(self) -> tuple[str, list[str]]:
        elan_bin = Path.home() / ".elan" / "bin"
        if self.lake_project_dir is not None:
            lake = shutil.which("lake") or str(elan_bin / "lake")
            lean_bin = subprocess.check_output(
                [*self.nice_prefix, lake, "env", "which", "lean"],
                cwd=str(self.lake_project_dir),
                text=True,
                env=self.env,
                timeout=self.timeout,
            ).strip()
            raw_lp = subprocess.check_output(
                [*self.nice_prefix, lake, "env", "sh", "-c", 'printf "%s" "$LEAN_PATH"'],
                cwd=str(self.lake_project_dir),
                text=True,
                env=self.env,
                timeout=self.timeout,
            ).strip()
            parts = [p for p in raw_lp.split(":") if p]
            if self.prebuilt_lib_dir is None:
                cand_lib = self.lake_project_dir / ".lake" / "build" / "lib" / "lean"
                if cand_lib.exists():
                    self.prebuilt_lib_dir = cand_lib.resolve()
            return lean_bin, parts

        lean_bin = shutil.which("lean") or str(elan_bin / "lean")
        libdir = subprocess.check_output(
            [*self.nice_prefix, lean_bin, "--print-libdir"],
            text=True,
            env=self.env,
            timeout=30.0,
        ).strip()
        cand_lean = Path(libdir) / "lean"
        lp = [str(cand_lean)] if cand_lean.exists() else [libdir]
        return lean_bin, lp

    def _prepare_staging_dir(self, stage_root: Path, sources: dict[str, str]) -> tuple[Path, Path, str]:
        src_dir = stage_root / "src"
        build_dir = stage_root / "build"
        src_dir.mkdir(parents=True, exist_ok=True)
        build_dir.mkdir(parents=True, exist_ok=True)

        if self.prebuilt_lib_dir is not None and self.prebuilt_lib_dir.exists():
            for olean_p in self.prebuilt_lib_dir.rglob("*.olean"):
                rel = olean_p.relative_to(self.prebuilt_lib_dir)
                dst = build_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(olean_p, dst)

        for mod, text in sources.items():
            rel_lean = Path(*mod.split(".")).with_suffix(".lean")
            sp = src_dir / rel_lean
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(text, encoding="utf-8")

        filtered_lp = [
            p
            for p in self.base_lean_path
            if self.prebuilt_lib_dir is None or Path(p).resolve() != self.prebuilt_lib_dir
        ]
        lean_path = ":".join([str(build_dir), *filtered_lp])
        return src_dir, build_dir, lean_path

    def compile_and_extract_axioms(
        self,
        sources: dict[str, str],
        compile_modules: Sequence[str],
        public_fqns_to_check: Sequence[tuple[str, str]],  # (module, fqn)
    ) -> tuple[bool, dict[str, tuple[str, ...]], str]:
        """Compile `compile_modules` in topological order and return `(ok, axioms_map, diagnostic)`."""
        dag = ImportDAG(sources)
        to_compile_set = set(compile_modules)
        ordered_mods = [m for m in dag.topological_order if m in to_compile_set]

        stage_root = Path(tempfile.mkdtemp(prefix="oleaner_dag_verify_"))
        try:
            src_dir, build_dir, lean_path = self._prepare_staging_dir(stage_root, sources)
            run_env = {**self.env, "LEAN_PATH": lean_path}

            for mod in ordered_mods:
                rel_base = Path(*mod.split("."))
                in_lean = src_dir / rel_base.with_suffix(".lean")
                out_olean = build_dir / rel_base.with_suffix(".olean")
                out_olean.parent.mkdir(parents=True, exist_ok=True)
                if out_olean.is_symlink() or out_olean.exists():
                    out_olean.unlink()

                cmd = [
                    *self.nice_prefix,
                    self.lean_bin,
                    *self.lean_options,
                    "-R",
                    str(src_dir),
                    "-o",
                    str(out_olean),
                    str(in_lean),
                ]
                proc = subprocess.run(
                    cmd,
                    cwd=str(src_dir),
                    capture_output=True,
                    text=True,
                    env=run_env,
                    timeout=self.timeout,
                )
                combined = proc.stdout + proc.stderr
                has_err = any(": error" in ln or ln.startswith("error") for ln in combined.splitlines())
                has_sorry = "declaration uses 'sorry'" in combined or "uses 'sorry'" in combined
                if proc.returncode != 0 or has_err or has_sorry:
                    return False, {}, f"{mod} failed: {combined.strip()[-600:]}"

            if not public_fqns_to_check:
                return True, {}, "ok"

            imp_mods = sorted({m for m, _ in public_fqns_to_check})
            witness_lines = [f"import {m}" for m in imp_mods]
            for _, fqn in public_fqns_to_check:
                witness_lines.append(f"#print axioms {fqn}")
            witness_p = src_dir / "_AxiomWitness.lean"
            witness_p.write_text("\n".join(witness_lines) + "\n", encoding="utf-8")

            w_proc = subprocess.run(
                [*self.nice_prefix, self.lean_bin, *self.lean_options, "-R", str(src_dir), str(witness_p)],
                cwd=str(src_dir),
                capture_output=True,
                text=True,
                env=run_env,
                timeout=self.timeout,
            )
            w_out = w_proc.stdout + w_proc.stderr
            if w_proc.returncode != 0 or any(": error" in ln for ln in w_out.splitlines()):
                return False, {}, f"axiom witness failed: {w_out.strip()[-600:]}"

            ax_map = parse_print_axioms_output(w_proc.stdout)
            for _, fqn in public_fqns_to_check:
                if fqn not in ax_map:
                    return False, ax_map, f"missing `#print axioms` entry for {fqn!r}"
                if "sorryAx" in ax_map[fqn]:
                    return False, ax_map, f"forbidden sorryAx in {fqn!r}"
            return True, ax_map, "ok"
        except subprocess.TimeoutExpired:
            return False, {}, f"Lean compilation timed out after {self.timeout}s"
        finally:
            shutil.rmtree(stage_root, ignore_errors=True)

    def __call__(
        self,
        before_sources: dict[str, str],
        after_sources: dict[str, str],
        touched_modules: set[str],
    ) -> tuple[bool, str]:
        dag_before = ImportDAG(before_sources)
        dag_after = ImportDAG(after_sources)

        # Compile every touched module PLUS any module in `after_sources` that depends on a touched module
        # (for large prebuilt Lake repos, restrict downstream recompilation to touched + their descendants
        # among modules touching the clone slice; for standalone repos without prebuilt .oleans, compile all
        # ancestors of touched modules too so `.olean`s exist!)
        compile_after: set[str] = set()
        for tm in touched_modules:
            if tm in dag_after.idx:
                if self.prebuilt_lib_dir is None:
                    compile_after |= dag_after.ancestors(tm)
                    compile_after |= dag_after.descendants(tm)
                else:
                    compile_after.add(tm)
                    # Also recompile any touched consumer's chain inside touched_modules or descendants if small
                    desc = dag_after.descendants(tm)
                    if len(desc) <= 16:
                        compile_after |= desc

        orig_touched = sorted(m for m in touched_modules if m in before_sources)
        pub_fqns: list[tuple[str, str]] = []
        for m in orig_touched:
            ctx = scan_module_context(m, before_sources[m])
            for d in ctx.lean_file.decls():
                if not _decl_is_private(d):
                    pub_fqns.append((m, ctx.fqn_of(d.name)))

        cache_key = tuple(
            (m, hashlib.sha256(before_sources[m].encode("utf-8")).hexdigest()) for m in orig_touched
        )
        if cache_key in self._baseline_axioms_cache:
            ax_before = self._baseline_axioms_cache[cache_key]
        else:
            compile_before: set[str] = set()
            if self.prebuilt_lib_dir is None:
                for m in orig_touched:
                    compile_before |= dag_before.ancestors(m)
            else:
                compile_before = set(orig_touched)
            ok_b, ax_before, msg_b = self.compile_and_extract_axioms(
                before_sources, sorted(compile_before), pub_fqns
            )
            if not ok_b:
                return False, f"baseline kernel check failed: {msg_b}"
            self._baseline_axioms_cache[cache_key] = ax_before

        ok_a, ax_after, msg_a = self.compile_and_extract_axioms(
            after_sources, sorted(compile_after), pub_fqns
        )
        if not ok_a:
            return False, msg_a

        for _, fqn in pub_fqns:
            if ax_before.get(fqn) != ax_after.get(fqn):
                return (
                    False,
                    f"axiom drift on {fqn}: before={ax_before.get(fqn)} vs after={ax_after.get(fqn)}",
                )

        self.last_axioms_before = dict(ax_before)
        self.last_axioms_after = dict(ax_after)
        return True, "ok"


# ---------------------------------------------------------------------------
# Corpus Audit Report Generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CorpusCrossFileAudit:
    file_count: int
    import_edge_count: int
    max_dag_depth: int
    root_module_count: int
    leaf_module_count: int
    dual_oracle_pairs_verified: int
    total_corpus_lines: int
    total_corpus_tokens: int
    isomorphic_proof_body_clusters: int
    cross_file_decl_clone_clusters: int
    cross_file_have_clone_clusters: int
    hoistable_clusters_total: int
    zero_edge_lca_clusters: int
    zero_edge_lca_token_savings: int
    edge_augmented_existing_clusters: int
    edge_augmented_existing_token_savings: int
    synthesized_module_clusters: int
    synthesized_module_token_savings: int
    total_estimated_hoistable_token_savings: int
    top_hoist_candidates: tuple[tuple[str, str, str, tuple[str, ...], int, bool, bool], ...]


def audit_corpus_cross_file_dag(
    module_sources: dict[str, str],
    protect_public: bool = True,
    respect_layering: bool = True,
    frozen_modules: set[str] | frozenset[str] = frozenset(),
    min_tokens: int = 12,
) -> CorpusCrossFileAudit:
    """Run a full Dual-Oracle cross-file import-DAG & LCA hoistability audit across `module_sources`."""
    dag, _oracle, dual_rep = verify_dual_oracle(module_sources)
    contexts = {m: scan_module_context(m, module_sources[m]) for m in dag.nodes}

    iso_buckets: dict[str, set[str]] = collections.defaultdict(set)
    for mod in dag.nodes:
        for d in contexts[mod].lean_file.decls():
            nonblank = [ln for ln in strip_comments(d.body).splitlines() if ln.strip()]
            if len(nonblank) < 3:
                continue
            norm = alpha_normalize_proof_body(d.body)
            if len(norm) < 24:
                continue
            digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
            iso_buckets[digest].add(mod)
    cross_iso_count = sum(1 for mods_s in iso_buckets.values() if len(mods_s) >= 2)

    clusters = discover_cross_file_clones(
        module_sources, dag=dag, contexts=contexts, min_tokens=min_tokens
    )
    decl_cls = [c for c in clusters if c.kind == "decl_clone"]
    have_cls = [c for c in clusters if c.kind != "decl_clone"]

    zero_lca_n = zero_lca_tok = 0
    edge_ex_n = edge_ex_tok = 0
    synth_n = synth_tok = 0
    top_list: list[tuple[str, str, str, tuple[str, ...], int, bool, bool]] = []

    for cl in clusters:
        opts = solve_cycle_free_placement(
            cl,
            dag=dag,
            contexts=contexts,
            frozen_modules=frozen_modules,
            protect_public=protect_public,
            respect_layering=respect_layering,
        )
        if not opts:
            continue
        best = opts[0]
        if best.is_synthesized_module:
            synth_n += 1
            synth_tok += best.estimated_token_savings
        elif len(best.new_consumer_imports) == 0:
            zero_lca_n += 1
            zero_lca_tok += best.estimated_token_savings
        else:
            edge_ex_n += 1
            edge_ex_tok += best.estimated_token_savings

        top_list.append(
            (
                cl.kind,
                best.hoisted_lemma_name,
                best.host_module,
                cl.consumer_modules,
                best.estimated_token_savings,
                best.is_synthesized_module,
                len(best.new_consumer_imports) == 0 and not best.is_synthesized_module,
            )
        )

    top_list.sort(key=lambda row: -row[4])
    return CorpusCrossFileAudit(
        file_count=dual_rep.node_count,
        import_edge_count=dual_rep.edge_count,
        max_dag_depth=dual_rep.max_depth,
        root_module_count=dual_rep.root_count,
        leaf_module_count=dual_rep.leaf_count,
        dual_oracle_pairs_verified=dual_rep.pairs_checked,
        total_corpus_lines=corpus_line_count(module_sources),
        total_corpus_tokens=corpus_token_count(module_sources),
        isomorphic_proof_body_clusters=cross_iso_count,
        cross_file_decl_clone_clusters=len(decl_cls),
        cross_file_have_clone_clusters=len(have_cls),
        hoistable_clusters_total=zero_lca_n + edge_ex_n + synth_n,
        zero_edge_lca_clusters=zero_lca_n,
        zero_edge_lca_token_savings=zero_lca_tok,
        edge_augmented_existing_clusters=edge_ex_n,
        edge_augmented_existing_token_savings=edge_ex_tok,
        synthesized_module_clusters=synth_n,
        synthesized_module_token_savings=synth_tok,
        total_estimated_hoistable_token_savings=zero_lca_tok + edge_ex_tok + synth_tok,
        top_hoist_candidates=tuple(top_list[:25]),
    )
