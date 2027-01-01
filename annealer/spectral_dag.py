r"""Spectral Fiedler DAG partitioning and alpha-normalized Weisfeiler-Lehman subproof clone detection.

Paired TeX & SEL formulation:
  TeX:  \lambda_2 = \min_{v \perp D^{1/2}\mathbf{1},\, \|v\|_2 = 1} v^\top \left(I - D^{-1/2} A D^{-1/2}\right) v
  SEL:  fiedler = @ (v.T * L_sym * ?v) / ||?v||^2   where (D_sqrt * 1).T * ?v == 0

Uses the Fiedler eigenvector v_2 of the symmetrized normalized import Laplacian to locate
minimum-conductance bottlenecks across large Lean 4 proof repositories, and alpha-normalizes
local tactic binders (`have`, `intro`, `let`) to detect isomorphic proof clones across separate modules.
"""
from __future__ import annotations

import collections
import hashlib
import math
import re
from dataclasses import dataclass

import numpy as np

from .proof import LeanFile
from .syntax import normalize_ws, strip_comments

LOCAL_BINDER_RE = re.compile(
    r"\b(?:have|let|intro|intros)\s+((?:[A-Za-z_][A-Za-z0-9_']*)(?:\s+[A-Za-z_][A-Za-z0-9_']*)*)"
)
IDENT_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_'.]*")
LEAN_KEYWORDS = frozenset({
    "by", "have", "let", "in", "show", "from", "fun", "match", "with", "if", "then", "else",
    "do", "return", "exact", "apply", "refine", "rw", "rwa", "simp", "simp_all", "intro",
    "intros", "obtain", "rcases", "cases", "induction", "constructor", "calc", "linarith",
    "nlinarith", "omega", "ring", "abel", "norm_num", "positivity", "gcongr", "aesop", "rfl",
    "trivial", "decide", "ext", "congr", "symm", "trans", "use", "exists",
})


@dataclass(frozen=True)
class SpectralPartition:
    nodes: list[str]
    edge_count: int
    fiedler_lambda2: float
    eigenvalues: list[float]
    part_a: list[str]
    part_b: list[str]
    cut_edges: int
    conductance: float


@dataclass(frozen=True)
class ProofCloneCluster:
    alpha_hash: str
    normalized_body: str
    line_count: int
    members: list[tuple[str, str]]  # (module_name, decl_name)


def parse_module_imports(module_sources: dict[str, str]) -> dict[str, list[str]]:
    """Extract internal DAG imports restricted to keys present in `module_sources`."""
    known = set(module_sources)
    imports: dict[str, list[str]] = {}
    for mod, src in module_sources.items():
        deps: list[str] = []
        for ln in src.splitlines()[:100]:
            s = ln.strip()
            if s.startswith("import "):
                for target in s[7:].split():
                    if target in known and target != mod and target not in deps:
                        deps.append(target)
        imports[mod] = deps
    return imports


def _connected_components(adj: np.ndarray) -> list[list[int]]:
    n = adj.shape[0]
    seen = [False] * n
    comps: list[list[int]] = []
    for start in range(n):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in range(n):
                if not seen[v] and adj[u, v] > 0:
                    seen[v] = True
                    stack.append(v)
        comps.append(comp)
    return comps


def fiedler_partition_dag(imports: dict[str, list[str]]) -> SpectralPartition:
    """Compute normalized Laplacian eigenvalues and minimum-conductance Fiedler sweep cut."""
    nodes = sorted(imports)
    n = len(nodes)
    if n < 2:
        return SpectralPartition(nodes, 0, 0.0, [0.0] * n, nodes, [], 0, 0.0)

    idx = {m: i for i, m in enumerate(nodes)}
    adj = np.zeros((n, n), dtype=np.float64)
    directed_edges = 0
    for u, deps in imports.items():
        ui = idx[u]
        for v in deps:
            if v in idx and v != u:
                vi = idx[v]
                directed_edges += 1
                adj[ui, vi] = 1.0
                adj[vi, ui] = 1.0

    components = _connected_components(adj)
    if len(components) > 1:
        components.sort(key=lambda c: (len(c), min(c)))
        left = set(components[0])
        part_a = sorted(nodes[i] for i in left)
        part_b = sorted(nodes[i] for i in range(n) if i not in left)
        return SpectralPartition(
            nodes=nodes,
            edge_count=directed_edges,
            fiedler_lambda2=0.0,
            eigenvalues=[0.0, 0.0],
            part_a=part_a,
            part_b=part_b,
            cut_edges=0,
            conductance=0.0,
        )

    deg = adj.sum(axis=1)
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    l_sym = np.eye(n) - (inv_sqrt[:, None] * adj * inv_sqrt[None, :])
    for i in range(n):
        if deg[i] == 0:
            l_sym[i, i] = 0.0

    evals, evecs = np.linalg.eigh(l_sym)
    evals = np.maximum(evals, 0.0)
    fiedler_vec = evecs[:, 1]
    order = np.argsort(fiedler_vec)

    total_vol = float(deg.sum())
    best_phi = math.inf
    best_k = max(1, n // 2)
    best_cut = 0

    in_s = np.zeros(n, dtype=bool)
    vol_s = 0.0
    cut = 0
    for k in range(1, n):
        u = int(order[k - 1])
        in_s[u] = True
        vol_s += float(deg[u])
        for v in range(n):
            if adj[u, v] > 0:
                if in_s[v]:
                    cut -= 1
                else:
                    cut += 1
        denom = min(vol_s, total_vol - vol_s)
        min_side = max(1, n // 20)
        if denom > 0 and (min_side <= k <= n - min_side or n < 10):
            phi = cut / denom
            if phi < best_phi:
                best_phi = phi
                best_k = k
                best_cut = cut

    if math.isinf(best_phi):
        best_phi = 0.0
    part_a = sorted(nodes[int(i)] for i in order[:best_k])
    part_b = sorted(nodes[int(i)] for i in order[best_k:])
    return SpectralPartition(
        nodes=nodes,
        edge_count=directed_edges,
        fiedler_lambda2=round(float(evals[1]), 6),
        eigenvalues=[round(float(x), 6) for x in evals[: min(6, n)]],
        part_a=part_a,
        part_b=part_b,
        cut_edges=int(best_cut),
        conductance=round(float(best_phi), 6),
    )


def alpha_normalize_proof_body(body: str) -> str:
    """Canonicalize locally bound tactic identifiers (`have h1`, `intro x`) to `_v0, _v1, ...`."""
    clean = strip_comments(body).strip()
    binder_map: dict[str, str] = {}
    for m in LOCAL_BINDER_RE.finditer(clean):
        for ident in m.group(1).split():
            if ident not in LEAN_KEYWORDS and ident not in binder_map:
                binder_map[ident] = f"_v{len(binder_map)}"

    def _sub(m: re.Match[str]) -> str:
        tok = m.group(0)
        return binder_map.get(tok, tok)

    normed = IDENT_TOKEN_RE.sub(_sub, clean)
    return normalize_ws(normed)


def find_isomorphic_proof_clusters(
    module_sources: dict[str, str],
    min_lines: int = 4,
    min_cluster_size: int = 2,
) -> list[ProofCloneCluster]:
    """Detect cross-file (or intra-file) alpha-isomorphic proof bodies of at least `min_lines`."""
    buckets: dict[str, list[tuple[str, str, int, str]]] = collections.defaultdict(list)
    for mod in sorted(module_sources):
        lf = LeanFile.parse(module_sources[mod])
        for d in lf.decls():
            nonblank = [ln for ln in strip_comments(d.body).splitlines() if ln.strip()]
            if len(nonblank) < min_lines:
                continue
            norm = alpha_normalize_proof_body(d.body)
            if len(norm) < 24:
                continue
            digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
            buckets[digest].append((mod, d.name, len(nonblank), norm))

    clusters: list[ProofCloneCluster] = []
    for digest, items in buckets.items():
        if len(items) >= min_cluster_size:
            clusters.append(
                ProofCloneCluster(
                    alpha_hash=digest,
                    normalized_body=items[0][3],
                    line_count=items[0][2],
                    members=[(m, dn) for m, dn, _, _ in items],
                )
            )
    clusters.sort(key=lambda c: (-len(c.members) * c.line_count, c.alpha_hash))
    return clusters
