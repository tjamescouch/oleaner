"""GPGPU & heterogeneous hardware cross-compilation for oLeaner via `@ocompute.omnijit`.

Packs Lean 4 proof files (`LeanFile`, `Decl`, `Have`, and `normal.py` statement trees)
and speculative candidate move batches into contiguous Struct-of-Arrays (SoA) NumPy
tensors, then compiles oLeaner's hot inner-loop stages through `ocompute`:

  1. `gpgpu_score_and_select_batch`:
     Fused `@oc.omnijit` kernel evaluating description-length energy (`tokens`,
     `automation_surcharge`, `have_nesting`, `decls`), delta-E, Metropolis
     acceptance probabilities, and per-replica `argmin` candidate selection across
     `R` parallel-tempering replicas (`T_1 < T_2 < ... < T_R`) and `B` candidate
     mutations. Uses strictly 32-bit WGSL-compatible carriers (`f32`, `i32`, `u1`)
     and <= 6 buffers so `ocompute` lowers the exact same IR graph to Metal MSL
     (`metal-jit` on Apple M3 Ultra), Clang C (`cpu-c-jit`), CUDA (`cuda`),
     WebGPU (`wgsl`), and JavaScript (`js`), plus `shard(...)` across devices.

  2. `gpgpu_prefilter_candidates`:
     Fused `@oc.omnijit` kernel evaluating 64-bit `fv_mask` lexical scope legality
     (`popcount64(cand_fv & ~outer_scope) <= max_params`), inline shadow conflict
     detection (`(cand_fv & use_shadow) == 0`), sticky >64-binder `fv_overflow`
     safe bypass, 64-bit `bag_sig` near-match popcount overlap, and dual-prime
     associative-commutative characteristic polynomial multiset fingerprints
     `prod_i (r + h(t_i)) mod p` over `ocompute.gf(2147483647)` and
     `ocompute.gf(2147483629)` (eliminating XOR `x ^ x = 0` multiplicity collisions).

  3. `gpgpu_replica_exchange_swaps`:
     Fused `@oc.omnijit` Parallel-Tempering Metropolis replica-exchange kernel.

Falls back to pure vectorized NumPy if `ocompute` is not installed.

Only the Metal and C JIT backends have been run. CUDA, WGSL and JS sources can be
emitted but have not been executed. In `scripts/benchmark_gpgpu.py` on an M3 Ultra
(2026-12-30) the Metal backend was slower than the NumPy fallback.
"""
from __future__ import annotations

import dataclasses
import hashlib
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .config import Config
from .moves import Move, _hyps, _var_types, is_automated
from .normal import ADD, COMM, MUL, REL, Node as ExprNode, _flatten, parse as parse_expr
from .proof import Decl, Have, LeanFile, iter_have_depths, parse_haves, proof_to_lines
from .syntax import ident_re, strip_comments, tokens

# ---------------------------------------------------------------------------
# Optional `ocompute` discovery & clean fallback shim

def _try_load_ocompute():
    try:
        import ocompute as _oc  # type: ignore
        return _oc
    except ImportError:
        pass
    search_roots = []
    if env_src := os.environ.get("OCOMPUTE_SRC"):
        search_roots.append(Path(env_src).expanduser())
    here = Path(__file__).resolve()
    search_roots.extend([
        Path("/Users/jamescouch/dev/ocompute-lead/src"),
        here.parents[2] / "ocompute-lead" / "src",
        here.parents[2] / "ocompute" / "src",
    ])
    for candidate in search_roots:
        if (candidate / "ocompute" / "__init__.py").exists():
            c_str = str(candidate)
            if c_str not in sys.path:
                sys.path.insert(0, c_str)
            try:
                import ocompute as _oc  # type: ignore
                return _oc
            except ImportError:
                continue
    return None


oc = _try_load_ocompute()
HAS_OCOMPUTE: bool = oc is not None


@dataclass(frozen=True)
class FallbackRecord:
    id: str
    parents: tuple[str, ...]
    stage: str
    target: str
    label: str
    device: str
    precision: str
    wall_s: float
    kernel_s: float
    compile_s: float = 0.0
    cached: bool = True
    counters: tuple = ()
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class FallbackEvidence:
    kind: str
    status: str
    detail: dict
    covers: tuple[str, ...]


@dataclass(frozen=True)
class FallbackWitness:
    """Drop-in Witness monad compatible with `ocompute.Witness` when ocompute is absent."""

    value: Any
    provenance: tuple[FallbackRecord, ...] = ()
    evidence: tuple[FallbackEvidence, ...] = ()

    @staticmethod
    def pure(x: Any) -> "FallbackWitness":
        return FallbackWitness(x)

    def map(self, fn):
        return FallbackWitness(fn(self.value), self.provenance, self.evidence)

    def bind(self, fn):
        w = fn(self.value)
        return FallbackWitness(w.value, self.provenance + tuple(w.provenance), self.evidence + tuple(w.evidence))

    @property
    def trust(self) -> str:
        if any(e.status in ("DISAGREE", "NOT-CONVERGED") for e in self.evidence):
            return "DISAGREE"
        if not self.provenance:
            return "PURE"
        covered = {rid for e in self.evidence if e.status in ("AGREE", "CHECKED") for rid in e.covers}
        hits = [r.id in covered for r in self.provenance]
        return "AGREE" if all(hits) else "PARTIAL" if any(hits) else "UNVERIFIED"

    def summary(self) -> str:
        return f"FallbackWitness(trust={self.trust}, stages={len(self.provenance)})"


# ---------------------------------------------------------------------------
# Constants, opcodes, and Mersenne / prime field parameters

P1_MOD = 2147483647  # 2^31 - 1 (Mersenne prime M_31)
P2_MOD = 2147483629  # largest prime < 2^31 - 1
AC_ROOT_P1 = 104729
AC_ROOT_P2 = 130073
PAD_CHILD_P1 = (1 - AC_ROOT_P1) % P1_MOD  # (AC_ROOT_P1 + PAD_CHILD_P1) == 1 mod P1_MOD
PAD_CHILD_P2 = (1 - AC_ROOT_P2) % P2_MOD  # (AC_ROOT_P2 + PAD_CHILD_P2) == 1 mod P2_MOD
MAX_AC_CHILDREN = 16

GF_P1 = oc.gf(P1_MOD) if HAS_OCOMPUTE else None
GF_P2 = oc.gf(P2_MOD) if HAS_OCOMPUTE else None

OP_FILE = 0
OP_DECL = 1
OP_HAVE = 2
OP_ATOM = 3
OP_VAR_SLOT = 4
OP_ADD = 5
OP_MUL = 6
OP_SUB = 7
OP_DIV = 8
OP_POW = 9
OP_NEG = 10
OP_APP = 11
OP_REL_COMM = 12
OP_REL_ORD = 13

FLAG_FROZEN = 1 << 0
FLAG_FV_OVERFLOW = 1 << 1
FLAG_REQUIRE_AC = 1 << 2
FLAG_TABU_DUP = 1 << 3
FLAG_FORBIDDEN = 1 << 4


def _expr_op_id(op: str | None, is_var: bool = False) -> int:
    if op is None:
        return OP_VAR_SLOT if is_var else OP_ATOM
    if op == "+":
        return OP_ADD
    if op == "*":
        return OP_MUL
    if op == "-":
        return OP_SUB
    if op == "/":
        return OP_DIV
    if op == "^":
        return OP_POW
    if op == "neg":
        return OP_NEG
    if op == "app":
        return OP_APP
    if op in COMM:
        return OP_REL_COMM
    return OP_REL_ORD


def _u32_hash_pair(tag: str) -> tuple[int, int]:
    digest = hashlib.blake2b(tag.encode("utf-8"), digest_size=16).digest()
    a = (int.from_bytes(digest[:8], "little") % (P1_MOD - 3)) + 2
    b = (int.from_bytes(digest[8:], "little") % (P2_MOD - 3)) + 2
    return int(a), int(b)


def _bag_bit_from_pair(h1: int, h2: int) -> int:
    bit = ((h1 * 0x9E3779B1) ^ (h2 * 0x85EBCA77)) & 63
    return 1 << bit


def split_u64_to_u32_pair(mask_u64: np.ndarray | int) -> tuple[int, int]:
    val = int(mask_u64) & 0xFFFFFFFFFFFFFFFF
    return val & 0xFFFFFFFF, (val >> 32) & 0xFFFFFFFF


def _popcount64_py(x: int) -> int:
    return (int(x) & 0xFFFFFFFFFFFFFFFF).bit_count()


# ---------------------------------------------------------------------------
# Dual-prime GF(p) AC-canonical multiset polynomial tree hashing

def _eval_expr_poly(
    node: ExprNode,
    var_slot: dict[str, int] | None,
    vars_set: set[str],
) -> tuple[int, int, list[int], list[int], int]:
    """Bottom-up dual-prime GF(P1) x GF(P2) hash and top-level child factors.

    For commutative operators (`+`, `*`, `=`, `!=`, `and`, `or`, `iff`), evaluates:
        H_AC(op, kids) = c_op * prod_i (r_op + h(kid_i)) mod p
    which is strictly invariant under child permutation and associative flattening,
    while preserving term multiplicity (`a + a != b + b`).
    For non-commutative operators (`<=`, `<`, `-`, `/`, `^`, `app`, `neg`), evaluates
    position-sensitive Horner accumulation so argument order is preserved.
    """
    if node.leaf is not None:
        if node.leaf in vars_set:
            if var_slot is None:
                h1, h2 = _u32_hash_pair("VAR:__anon__")
            else:
                h1, h2 = _u32_hash_pair(f"VAR:#{var_slot[node.leaf]}")
        else:
            h1, h2 = _u32_hash_pair(f"ATOM:{node.leaf}")
        sig = _bag_bit_from_pair(h1, h2)
        return h1, h2, [h1], [h2], sig

    op = node.op or "app"
    c1, c2 = _u32_hash_pair(f"OP:{op}:c")
    r1, r2 = _u32_hash_pair(f"OP:{op}:r")
    kid_vals = [_eval_expr_poly(k, var_slot, vars_set) for k in node.kids]
    bag_sig = _bag_bit_from_pair(c1, c2)
    for kv in kid_vals:
        bag_sig |= kv[4]

    if op in COMM:
        prod1, prod2 = c1, c2
        ch1: list[int] = []
        ch2: list[int] = []
        for k1, k2, _, _, _ in kid_vals:
            f1 = (r1 + k1) % P1_MOD or 1
            f2 = (r2 + k2) % P2_MOD or 1
            prod1 = (prod1 * f1) % P1_MOD
            prod2 = (prod2 * f2) % P2_MOD
            # Encode operator-tagged factor relative to global AC_ROOT so top-level
            # GPU `prod (AC_ROOT + slot)` reproduces the exact multiset fingerprint.
            ch1.append((f1 - AC_ROOT_P1) % P1_MOD)
            ch2.append((f2 - AC_ROOT_P2) % P2_MOD)
        ch1.append((c1 - AC_ROOT_P1) % P1_MOD)
        ch2.append((c2 - AC_ROOT_P2) % P2_MOD)
        return prod1, prod2, ch1, ch2, bag_sig

    # Ordered / non-commutative Horner polynomial
    acc1, acc2 = c1, c2
    ch1 = [(c1 - AC_ROOT_P1) % P1_MOD]
    ch2 = [(c2 - AC_ROOT_P2) % P2_MOD]
    pw1, pw2 = r1, r2
    for idx, (k1, k2, _, _, _) in enumerate(kid_vals):
        term1 = (k1 * pw1 + idx + 1) % P1_MOD
        term2 = (k2 * pw2 + idx + 1) % P2_MOD
        acc1 = (acc1 * r1 + term1) % P1_MOD
        acc2 = (acc2 * r2 + term2) % P2_MOD
        # Wrap each ordered argument position into a distinct multiplicative factor
        pos_c1, pos_c2 = _u32_hash_pair(f"ORD:{op}:{idx}")
        f1 = (pos_c1 + k1) % P1_MOD or 1
        f2 = (pos_c2 + k2) % P2_MOD or 1
        ch1.append((f1 - AC_ROOT_P1) % P1_MOD)
        ch2.append((f2 - AC_ROOT_P2) % P2_MOD)
        pw1 = (pw1 * r1) % P1_MOD
        pw2 = (pw2 * r2) % P2_MOD
    return acc1, acc2, ch1, ch2, bag_sig


def _sort_expr_by_poly(node: ExprNode, var_slot: dict[str, int] | None, vars_set: set[str]) -> ExprNode:
    if node.leaf is not None:
        return node
    kids = [_sort_expr_by_poly(k, var_slot, vars_set) for k in node.kids]
    if node.op in COMM:
        scored = [(_eval_expr_poly(k, var_slot, vars_set)[:2], i, k) for i, k in enumerate(kids)]
        scored.sort(key=lambda item: (item[0], item[1]))
        kids = [item[2] for item in scored]
    return ExprNode(node.op, kids)


def _first_var_order(node: ExprNode, vars_set: set[str]) -> list[str]:
    out: list[str] = []

    def walk(n: ExprNode) -> None:
        if n.leaf is not None:
            if n.leaf in vars_set and n.leaf not in out:
                out.append(n.leaf)
        else:
            for k in n.kids:
                walk(k)

    walk(node)
    return out


def pack_ac_statement_factors(
    typ: str,
    vars_map: dict[str, tuple[str, str]],
    max_children: int = MAX_AC_CHILDREN,
) -> tuple[np.ndarray, np.ndarray, list[str], int] | None:
    """Pack a statement's AC-canonical multiset polynomial factors into `uint32[M]` mod P1, P2.

    Returns `(factors_p1, factors_p2, var_order, bag_sig_u64)` or `None` if no
    scope variables appear in `typ`.
    """
    vars_set = set(vars_map.keys())
    if not vars_set:
        return None
    tree = parse_expr(typ)
    p1_slots = np.full(max_children, PAD_CHILD_P1, dtype=np.uint32)
    p2_slots = np.full(max_children, PAD_CHILD_P2, dtype=np.uint32)

    if tree is not None:
        tree = _flatten(tree)
        tree = _sort_expr_by_poly(tree, None, vars_set)
        order = _first_var_order(tree, vars_set)
        for _ in range(3):
            slot = {v: i for i, v in enumerate(order)}
            tree = _sort_expr_by_poly(tree, slot, vars_set)
            new_order = _first_var_order(tree, vars_set)
            if new_order == order:
                break
            order = new_order
        if not order:
            return None
        slot = {v: i for i, v in enumerate(order)}
        _, _, ch1, ch2, bag_sig = _eval_expr_poly(tree, slot, vars_set)
    else:
        # Fallback for opaque syntax (binders/set notation), matching moves._canonical
        toks = tokens(typ)
        order = []
        norm_toks = []
        for t in toks:
            if t in vars_set:
                if t not in order:
                    order.append(t)
                norm_toks.append(f"#{order.index(t)}")
            else:
                norm_toks.append(t)
        if not order:
            return None
        h1, h2 = _u32_hash_pair("OPAQUE:" + " ".join(norm_toks))
        ch1 = [(h1 - AC_ROOT_P1) % P1_MOD]
        ch2 = [(h2 - AC_ROOT_P2) % P2_MOD]
        bag_sig = _bag_bit_from_pair(h1, h2)

    # Fold variable type signature (`|| T0 T1 ...`) as an extra factor so variables of
    # different Lean types (`Nat` vs `Real`) never unify to the same AC fingerprint.
    type_tag = "TYPES:" + " ".join(vars_map[v][1] for v in order)
    t1, t2 = _u32_hash_pair(type_tag)
    ch1.append((t1 - AC_ROOT_P1) % P1_MOD)
    ch2.append((t2 - AC_ROOT_P2) % P2_MOD)
    bag_sig |= _bag_bit_from_pair(t1, t2)

    if len(ch1) <= max_children:
        for j, (v1, v2) in enumerate(zip(ch1, ch2)):
            p1_slots[j] = np.uint32(v1)
            p2_slots[j] = np.uint32(v2)
    else:
        # Fold overflow factors losslessly into the final slot mod P1, P2
        for j in range(max_children - 1):
            p1_slots[j] = np.uint32(ch1[j])
            p2_slots[j] = np.uint32(ch2[j])
        rem1, rem2 = 1, 1
        for v1, v2 in zip(ch1[max_children - 1 :], ch2[max_children - 1 :]):
            rem1 = (rem1 * ((AC_ROOT_P1 + v1) % P1_MOD)) % P1_MOD
            rem2 = (rem2 * ((AC_ROOT_P2 + v2) % P2_MOD)) % P2_MOD
        p1_slots[max_children - 1] = np.uint32((rem1 - AC_ROOT_P1) % P1_MOD)
        p2_slots[max_children - 1] = np.uint32((rem2 - AC_ROOT_P2) % P2_MOD)

    return p1_slots, p2_slots, order, int(bag_sig) & 0xFFFFFFFFFFFFFFFF


# ---------------------------------------------------------------------------
# Struct-of-Arrays (SoA) Proof AST & Candidate Move Batch Packing

@dataclass
class DeclEnergyRecord:
    name: str
    tok_count: float
    auto_cost: float
    nesting_units: float
    scope_names: tuple[str, ...]
    fv_overflow: bool
    decl_fv_mask: int
    decl_scope_mask: int


@dataclass
class ProofSoA:
    """Flat Struct-of-Arrays representation of a LeanFile's mutable proof forest."""

    op_id: np.ndarray                 # uint32[N]
    decl_idx: np.ndarray              # int32[N]
    parent_idx: np.ndarray            # int32[N]
    subtree_tokens: np.ndarray        # float32[N]
    automation_surcharge: np.ndarray  # float32[N]
    have_depth: np.ndarray            # int32[N]
    fv_mask: np.ndarray               # uint64[N]
    fv_u32: np.ndarray                # uint32[N, 2] (lo32, hi32)
    outer_scope_mask: np.ndarray      # uint64[N]
    outer_scope_u32: np.ndarray       # uint32[N, 2] (lo32, hi32)
    fv_overflow: np.ndarray           # uint8[N]
    child_hashes: np.ndarray          # uint32[N, MAX_AC_CHILDREN]
    ac_fingerprint: np.ndarray        # uint64[N]
    bag_sig: np.ndarray               # uint64[N]
    decl_records: dict[str, DeclEnergyRecord] = field(default_factory=dict)
    decl_order: list[str] = field(default_factory=list)

    @property
    def num_nodes(self) -> int:
        return int(self.op_id.shape[0])

    @property
    def total_tokens(self) -> float:
        return float(sum(r.tok_count for r in self.decl_records.values()))

    @property
    def total_automation(self) -> float:
        return float(sum(r.auto_cost for r in self.decl_records.values()))

    @property
    def total_nesting(self) -> float:
        return float(sum(r.nesting_units for r in self.decl_records.values()))

    @property
    def num_decls(self) -> int:
        return len(self.decl_records)

    def energy_total(self, cfg: Config) -> float:
        return (
            cfg.w_tokens * self.total_tokens
            + self.total_automation
            + cfg.w_nesting * self.total_nesting
            + cfg.w_decl * self.num_decls
        )


def _compute_scope_table(d: Decl) -> tuple[dict[str, int], bool, int]:
    """Map lexical binders, intro variables, and local `have` names in `d` to bit positions 0..63."""
    names: list[str] = []
    binders, _ = d.binders_and_type()
    for b in binders:
        for n in b.names:
            if n not in names:
                names.append(n)
    vars_map = _var_types(d)
    for v in vars_map:
        if v not in names:
            names.append(v)
    top_count = len(names)
    lines = d.tactic_lines()
    if lines is not None:
        for h, _depth in iter_have_depths(lines):
            if not h.anonymous and h.name not in names:
                names.append(h.name)
            for hb in h.binders:
                for hn in hb.names:
                    if hn not in names:
                        names.append(hn)
    overflow = len(names) > 64
    table = {n: idx for idx, n in enumerate(names[:64])}
    top_mask = 0
    for n in names[: min(top_count, 64)]:
        top_mask |= 1 << table[n]
    return table, overflow, top_mask


def _text_fv_mask(text: str, scope_table: dict[str, int]) -> int:
    if not scope_table:
        return 0
    toks = set(tokens(text))
    mask = 0
    for name, bit in scope_table.items():
        if name in toks:
            mask |= 1 << bit
    return mask


def _score_decl_fast(d: Decl, cfg: Config) -> DeclEnergyRecord:
    ts = tokens(d.signature + " " + d.body)
    tok_count = float(len(ts) + 2)
    auto_cost = float(sum(cfg.automation_cost.get(t, 0.0) for t in ts))
    nest_units = 0.0
    lines = d.tactic_lines()
    if lines is not None:
        for _h, depth in iter_have_depths(lines):
            nest_units += float(depth + 1)
    scope_table, overflow, top_mask = _compute_scope_table(d)
    decl_fv = _text_fv_mask(d.body, scope_table)
    return DeclEnergyRecord(
        name=d.name,
        tok_count=tok_count,
        auto_cost=auto_cost,
        nesting_units=nest_units,
        scope_names=tuple(scope_table.keys()),
        fv_overflow=overflow,
        decl_fv_mask=decl_fv,
        decl_scope_mask=top_mask,
    )


def pack_proof_soa(f: LeanFile, cfg: Config) -> ProofSoA:
    """Flatten `LeanFile` declarations, nested `have`s, and expression trees into SoA NumPy buffers."""
    op_ids: list[int] = []
    decl_idxs: list[int] = []
    parent_idxs: list[int] = []
    sub_toks: list[float] = []
    auto_costs: list[float] = []
    have_depths: list[int] = []
    fv_masks: list[int] = []
    scope_masks: list[int] = []
    fv_overflows: list[int] = []
    child_hash_rows: list[np.ndarray] = []
    ac_fps: list[int] = []
    bag_sigs: list[int] = []

    def add_node(
        op: int,
        d_idx: int,
        parent: int,
        tok_v: float,
        auto_v: float,
        depth_v: int,
        fv_m: int,
        sc_m: int,
        ovf: bool,
        ch_row: np.ndarray | None = None,
        ac_fp: int = 0,
        bsig: int = 0,
    ) -> int:
        idx = len(op_ids)
        op_ids.append(op)
        decl_idxs.append(d_idx)
        parent_idxs.append(parent)
        sub_toks.append(tok_v)
        auto_costs.append(auto_v)
        have_depths.append(depth_v)
        fv_masks.append(fv_m & 0xFFFFFFFFFFFFFFFF)
        scope_masks.append(sc_m & 0xFFFFFFFFFFFFFFFF)
        fv_overflows.append(1 if ovf else 0)
        child_hash_rows.append(
            ch_row if ch_row is not None else np.full(MAX_AC_CHILDREN, PAD_CHILD_P1, dtype=np.uint32)
        )
        ac_fps.append(ac_fp & 0xFFFFFFFFFFFFFFFF)
        bag_sigs.append(bsig & 0xFFFFFFFFFFFFFFFF)
        return idx

    # Root file node (index 0)
    add_node(OP_FILE, -1, -1, 0.0, 0.0, 0, 0, 0, False)

    decl_records: dict[str, DeclEnergyRecord] = {}
    decl_order: list[str] = []

    for d_idx, d in enumerate(f.decls()):
        rec = _score_decl_fast(d, cfg)
        decl_records[d.name] = rec
        decl_order.append(d.name)
        scope_table, overflow, top_mask = _compute_scope_table(d)
        vars_map = _var_types(d)
        _, decl_typ = d.binders_and_type()
        packed_decl_ac = pack_ac_statement_factors(decl_typ, vars_map)
        if packed_decl_ac is not None:
            ch_p1, ch_p2, _, bsig = packed_decl_ac
            fp1 = int(np.prod((ch_p1.astype(np.uint64) + AC_ROOT_P1) % P1_MOD) % P1_MOD) if False else 0
            # exact modular product without uint64 overflow
            p1_acc, p2_acc = 1, 1
            for x1, x2 in zip(ch_p1.tolist(), ch_p2.tolist()):
                p1_acc = (p1_acc * ((AC_ROOT_P1 + int(x1)) % P1_MOD)) % P1_MOD
                p2_acc = (p2_acc * ((AC_ROOT_P2 + int(x2)) % P2_MOD)) % P2_MOD
            decl_fp = ((p1_acc & 0x7FFFFFFF) << 31) | (p2_acc & 0x7FFFFFFF)
        else:
            ch_p1 = np.full(MAX_AC_CHILDREN, PAD_CHILD_P1, dtype=np.uint32)
            h1, h2 = _u32_hash_pair("DECL:" + d.statement_key())
            decl_fp = ((h1 & 0x7FFFFFFF) << 31) | (h2 & 0x7FFFFFFF)
            bsig = _bag_bit_from_pair(h1, h2)

        decl_node_idx = add_node(
            OP_DECL,
            d_idx,
            0,
            rec.tok_count,
            rec.auto_cost,
            int(rec.nesting_units),
            rec.decl_fv_mask,
            rec.decl_scope_mask,
            overflow,
            ch_p1,
            decl_fp,
            bsig,
        )

        lines = d.tactic_lines()
        if lines is not None:
            running_scope = top_mask
            for h in parse_haves(lines):
                h_toks = tokens(h.header() + " := " + h.proof)
                h_auto = float(sum(cfg.automation_cost.get(t, 0.0) for t in h_toks))
                local_scope = running_scope
                for hb in h.binders:
                    for hn in hb.names:
                        if hn in scope_table:
                            local_scope |= 1 << scope_table[hn]
                h_fv = _text_fv_mask(h.type + " " + h.proof, scope_table)
                packed_h = pack_ac_statement_factors(h.type, vars_map) if not h.binders else None
                if packed_h is not None:
                    h_ch1, h_ch2, _, h_bsig = packed_h
                    p1_acc, p2_acc = 1, 1
                    for x1, x2 in zip(h_ch1.tolist(), h_ch2.tolist()):
                        p1_acc = (p1_acc * ((AC_ROOT_P1 + int(x1)) % P1_MOD)) % P1_MOD
                        p2_acc = (p2_acc * ((AC_ROOT_P2 + int(x2)) % P2_MOD)) % P2_MOD
                    h_fp = ((p1_acc & 0x7FFFFFFF) << 31) | (p2_acc & 0x7FFFFFFF)
                else:
                    h_ch1 = np.full(MAX_AC_CHILDREN, PAD_CHILD_P1, dtype=np.uint32)
                    h1, h2 = _u32_hash_pair("HAVE:" + h.type)
                    h_fp = ((h1 & 0x7FFFFFFF) << 31) | (h2 & 0x7FFFFFFF)
                    h_bsig = _bag_bit_from_pair(h1, h2)

                h_node = add_node(
                    OP_HAVE,
                    d_idx,
                    decl_node_idx,
                    float(len(h_toks)),
                    h_auto,
                    1,
                    h_fv,
                    local_scope,
                    overflow,
                    h_ch1,
                    h_fp,
                    h_bsig,
                )

                expr = parse_expr(h.type)
                if expr is not None:
                    expr = _flatten(expr)

                    def emit_expr(en: ExprNode, par: int) -> None:
                        is_v = en.leaf is not None and en.leaf in vars_map
                        e_fv = (1 << scope_table[en.leaf]) if (en.leaf and en.leaf in scope_table) else 0
                        e_idx = add_node(
                            _expr_op_id(en.op, is_v),
                            d_idx,
                            par,
                            1.0 if en.leaf is not None else 0.0,
                            0.0,
                            0,
                            e_fv,
                            local_scope,
                            overflow,
                        )
                        for ek in en.kids:
                            emit_expr(ek, e_idx)

                    emit_expr(expr, h_node)

                if not h.anonymous and h.name in scope_table:
                    running_scope |= 1 << scope_table[h.name]

    fv_arr = np.asarray(fv_masks, dtype=np.uint64)
    sc_arr = np.asarray(scope_masks, dtype=np.uint64)
    fv_u32 = np.column_stack([
        (fv_arr & np.uint64(0xFFFFFFFF)).astype(np.uint32),
        (fv_arr >> np.uint64(32)).astype(np.uint32),
    ])
    sc_u32 = np.column_stack([
        (sc_arr & np.uint64(0xFFFFFFFF)).astype(np.uint32),
        (sc_arr >> np.uint64(32)).astype(np.uint32),
    ])

    return ProofSoA(
        op_id=np.asarray(op_ids, dtype=np.uint32),
        decl_idx=np.asarray(decl_idxs, dtype=np.int32),
        parent_idx=np.asarray(parent_idxs, dtype=np.int32),
        subtree_tokens=np.asarray(sub_toks, dtype=np.float32),
        automation_surcharge=np.asarray(auto_costs, dtype=np.float32),
        have_depth=np.asarray(have_depths, dtype=np.int32),
        fv_mask=fv_arr,
        fv_u32=np.ascontiguousarray(fv_u32),
        outer_scope_mask=sc_arr,
        outer_scope_u32=np.ascontiguousarray(sc_u32),
        fv_overflow=np.asarray(fv_overflows, dtype=np.uint8),
        child_hashes=np.ascontiguousarray(np.vstack(child_hash_rows).astype(np.uint32)),
        ac_fingerprint=np.asarray(ac_fps, dtype=np.uint64),
        bag_sig=np.asarray(bag_sigs, dtype=np.uint64),
        decl_records=decl_records,
        decl_order=decl_order,
    )


@dataclass
class CandidateBatchSoA:
    """SoA batch of `B` candidate mutations ready for `@oc.omnijit` pre-filter & scoring."""

    moves: list[Move]
    candidates: list[LeanFile | None]
    touched_sets: list[set[str]]
    replica_owners: np.ndarray        # int32[B] (-1 if shared across all replicas)
    cand_features: np.ndarray         # float32[B, 4]: [tokens, auto, nesting, decls]
    meta_u32: np.ndarray              # uint32[B, 8]: [fv_lo, fv_hi, sc_lo, sc_hi, sh_lo, sh_hi, max_params, flags]
    bag_sigs_u32: np.ndarray          # uint32[B, 4]: [sig_a_lo, sig_a_hi, sig_b_lo, sig_b_hi]
    ac_children_a_p1: np.ndarray      # uint32[B, MAX_AC_CHILDREN]
    ac_children_b_p1: np.ndarray      # uint32[B, MAX_AC_CHILDREN]
    ac_children_a_p2: np.ndarray      # uint32[B, MAX_AC_CHILDREN]
    ac_children_b_p2: np.ndarray      # uint32[B, MAX_AC_CHILDREN]

    @property
    def batch_size(self) -> int:
        return len(self.moves)


def _has_forbidden(cand: LeanFile, orig: LeanFile, target: str, cfg: Config) -> bool:
    t0, t1 = orig.get(target), cand.get(target)
    if t0 is None or t1 is None or t0.statement_key() != t1.statement_key():
        return True
    raw0 = [c for c in orig.chunks if not isinstance(c, Decl)]
    raw1 = [c for c in cand.chunks if not isinstance(c, Decl)]
    if raw0 != raw1:
        return True
    for d in cand.decls():
        text = strip_comments(d.prefix + d.signature + d.body)
        for bad in cfg.forbidden:
            if ident_re(bad).search(text):
                return True
    return False


def pack_candidate_batch_soa(
    base_file: LeanFile,
    base_soa: ProofSoA,
    orig_file: LeanFile,
    target: str,
    moves: Sequence[Move],
    cfg: Config,
    *,
    frozen: set[str] | None = None,
    tabu_descriptions: set[str] | None = None,
    replica_owner: int = -1,
) -> CandidateBatchSoA:
    """Apply and pack `moves` into contiguous SoA tensors using incremental per-decl deltas."""
    frozen = frozen or set()
    tabu_descriptions = tabu_descriptions or set()
    B = max(1, len(moves))

    cand_features = np.zeros((B, 4), dtype=np.float32)
    meta_u32 = np.zeros((B, 8), dtype=np.uint32)
    bag_sigs_u32 = np.zeros((B, 4), dtype=np.uint32)
    ch_a_p1 = np.full((B, MAX_AC_CHILDREN), PAD_CHILD_P1, dtype=np.uint32)
    ch_b_p1 = np.full((B, MAX_AC_CHILDREN), PAD_CHILD_P1, dtype=np.uint32)
    ch_a_p2 = np.full((B, MAX_AC_CHILDREN), PAD_CHILD_P2, dtype=np.uint32)
    ch_b_p2 = np.full((B, MAX_AC_CHILDREN), PAD_CHILD_P2, dtype=np.uint32)

    candidates: list[LeanFile | None] = []
    touched_sets: list[set[str]] = []
    owners = np.full(B, replica_owner, dtype=np.int32)

    if not moves:
        # Dummy padded 1-element masked batch (ocompute disallows shape 0)
        meta_u32[0, 7] = np.uint32(FLAG_TABU_DUP)
        return CandidateBatchSoA([], [None], [set()], owners, cand_features, meta_u32, bag_sigs_u32, ch_a_p1, ch_b_p1, ch_a_p2, ch_b_p2)

    base_tok = base_soa.total_tokens
    base_auto = base_soa.total_automation
    base_nest = base_soa.total_nesting

    # Cache per-decl scope metadata on base_file for fast fv_mask extraction
    decl_scope_cache: dict[str, tuple[dict[str, int], bool, int, dict[str, tuple[str, str]], list[Have]]] = {}
    for d in base_file.decls():
        st, ovf, tm = _compute_scope_table(d)
        vm = _var_types(d)
        lines = d.tactic_lines()
        hs = parse_haves(lines) if lines is not None else []
        decl_scope_cache[d.name] = (st, ovf, tm, vm, hs)

    for idx, mv in enumerate(moves):
        flags = 0
        if mv.target in frozen:
            flags |= FLAG_FROZEN
        if mv.describe() in tabu_descriptions:
            flags |= FLAG_TABU_DUP

        fv_mask = 0
        sc_mask = 0
        sh_mask = 0
        max_params = 64
        sig_a, sig_b = 0, 0

        if mv.target in decl_scope_cache:
            st, ovf, top_m, vm, hs = decl_scope_cache[mv.target]
            if ovf:
                flags |= FLAG_FV_OVERFLOW
            if mv.kind == "extract_have":
                hk = int(mv.args.get("have", 0))
                if hk < len(hs):
                    h = hs[hk]
                    # Only h.binders remain bound when `h` is lifted to a standalone theorem!
                    binder_sc = 0
                    for hb in h.binders:
                        for hn in hb.names:
                            if hn in st:
                                binder_sc |= 1 << st[hn]
                    # 1) Any `d`-outer variable free in `h.type` not bound by `h.binders` is guaranteed out-of-scope.
                    type_fv = _text_fv_mask(h.type, st) & top_m
                    # 2) Any earlier local `have` in `d` (not already a top-level decl and not locally rebound in `h.proof`)
                    #    referenced in `h.type` or `h.proof` is guaranteed out-of-scope before `d`.
                    earlier_mask = 0
                    h_comb_toks = set(tokens(h.type + " " + h.proof))
                    top_decl_names = set(base_file.names())
                    for prev_h in hs[:hk]:
                        if not prev_h.anonymous and prev_h.name not in top_decl_names and prev_h.name in st:
                            if f"have {prev_h.name}" not in h.proof and prev_h.name in h_comb_toks:
                                earlier_mask |= 1 << st[prev_h.name]
                    fv_mask = type_fv | earlier_mask
                    sc_mask = binder_sc
                    max_params = 0
            elif mv.kind == "delete_have":
                hk = int(mv.args.get("have", 0))
                d_obj = base_file.get(mv.target)
                d_lines = d_obj.tactic_lines() if d_obj is not None else None
                if d_lines is not None and hk < len(hs):
                    h = hs[hk]
                    # If deleting `have h` leaves `h.name` referenced in `lines[h.end:]`
                    # (and `h.name` is neither anonymous, nor a top-level decl, nor rebound later),
                    # set `fv_mask & sh_mask != 0` so `gpgpu_prefilter_candidates` prunes it in 1 cycle!
                    if (
                        not h.anonymous
                        and h.name in st
                        and h.name not in set(base_file.names())
                        and not h.name[0].isupper()
                    ):
                        tail_text = " ".join(d_lines[h.end :])
                        if f"have {h.name}" not in tail_text:
                            fv_mask = _text_fv_mask(tail_text, st)
                            sh_mask = 1 << st[h.name]
            elif mv.kind == "generalize":
                h_indices = list(mv.args.get("haves", []))
                flags |= FLAG_REQUIRE_AC
                sc_mask = 0
                max_params = 11  # len(FRESH_VARS)
                if len(h_indices) >= 2 and all(k < len(hs) for k in h_indices):
                    h0 = hs[h_indices[0]]
                    fv_mask = _text_fv_mask(h0.type, st)
                    p0 = pack_ac_statement_factors(h0.type, vm)
                    # Check all instances against h0; pick first mismatching instance if any so GPU flags mismatch
                    chosen_other = pack_ac_statement_factors(hs[h_indices[1]].type, vm)
                    for hk in h_indices[1:]:
                        pk = pack_ac_statement_factors(hs[hk].type, vm)
                        if pk is None or p0 is None or not (np.array_equal(p0[0], pk[0]) and np.array_equal(p0[1], pk[1])):
                            chosen_other = pk
                            break
                    if p0 is not None and chosen_other is not None:
                        ch_a_p1[idx] = p0[0]
                        ch_a_p2[idx] = p0[1]
                        sig_a = p0[3]
                        ch_b_p1[idx] = chosen_other[0]
                        ch_b_p2[idx] = chosen_other[1]
                        sig_b = chosen_other[3]
                    else:
                        # Force AC mismatch if unparseable / variable-free
                        ch_a_p1[idx, 0] = np.uint32(2)
                        ch_b_p1[idx, 0] = np.uint32(3)
                else:
                    ch_a_p1[idx, 0] = np.uint32(2)
                    ch_b_p1[idx, 0] = np.uint32(3)

        res = mv.apply(base_file) if (flags & FLAG_FROZEN) == 0 else None
        if res is None:
            flags |= FLAG_TABU_DUP
            candidates.append(None)
            touched_sets.append(set())
            cand_features[idx] = (base_tok, base_auto, base_nest, float(base_soa.num_decls))
        else:
            cand, touched = res
            if _has_forbidden(cand, orig_file, target, cfg):
                flags |= FLAG_FORBIDDEN
            candidates.append(cand)
            touched_sets.append(touched)

            # Incremental O(|touched|) delta over ProofSoA per-declaration records!
            cand_names = set(cand.names())
            base_names = set(base_soa.decl_records.keys())
            removed = base_names - cand_names
            recompute = (touched & cand_names) | (cand_names - base_names)

            tok_v = base_tok
            auto_v = base_auto
            nest_v = base_nest
            for rname in removed | (touched & base_names):
                old_r = base_soa.decl_records[rname]
                tok_v -= old_r.tok_count
                auto_v -= old_r.auto_cost
                nest_v -= old_r.nesting_units
            for cname in recompute:
                cd = cand.get(cname)
                if cd is not None:
                    new_r = _score_decl_fast(cd, cfg)
                    tok_v += new_r.tok_count
                    auto_v += new_r.auto_cost
                    nest_v += new_r.nesting_units
            cand_features[idx] = (tok_v, auto_v, nest_v, float(len(cand_names)))

        fv_lo, fv_hi = split_u64_to_u32_pair(fv_mask)
        sc_lo, sc_hi = split_u64_to_u32_pair(sc_mask)
        sh_lo, sh_hi = split_u64_to_u32_pair(sh_mask)
        sa_lo, sa_hi = split_u64_to_u32_pair(sig_a)
        sb_lo, sb_hi = split_u64_to_u32_pair(sig_b)

        meta_u32[idx] = (fv_lo, fv_hi, sc_lo, sc_hi, sh_lo, sh_hi, max_params, flags)
        bag_sigs_u32[idx] = (sa_lo, sa_hi, sb_lo, sb_hi)

    return CandidateBatchSoA(
        moves=list(moves),
        candidates=candidates,
        touched_sets=touched_sets,
        replica_owners=owners,
        cand_features=cand_features,
        meta_u32=meta_u32,
        bag_sigs_u32=bag_sigs_u32,
        ac_children_a_p1=ch_a_p1,
        ac_children_b_p1=ch_b_p1,
        ac_children_a_p2=ch_a_p2,
        ac_children_b_p2=ch_b_p2,
    )


# ---------------------------------------------------------------------------
# Pure NumPy Reference Implementations (Fallback & Equivalence Oracle)

def _popcount_u32_numpy(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint32, copy=True)
    x = x - ((x >> np.uint32(1)) & np.uint32(0x55555555))
    x = (x & np.uint32(0x33333333)) + ((x >> np.uint32(2)) & np.uint32(0x33333333))
    x = (x + (x >> np.uint32(4))) & np.uint32(0x0F0F0F0F)
    return (x * np.uint32(0x01010101)) >> np.uint32(24)


def numpy_score_and_select_batch(
    cand_features: np.ndarray,
    weights: np.ndarray,
    replica_state: np.ndarray,
    cand_valid: np.ndarray,
    u_rand: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cf_f32 = np.asarray(cand_features, dtype=np.float32)
    w_f32 = np.asarray(weights, dtype=np.float32)
    rs_f32 = np.asarray(replica_state, dtype=np.float32)
    cv_f32 = np.asarray(cand_valid, dtype=np.float32)
    ur_f32 = np.asarray(u_rand, dtype=np.float32)

    cand_E = (
        cf_f32[:, 0] * w_f32[0]
        + cf_f32[:, 1] * w_f32[1]
        + cf_f32[:, 2] * w_f32[2]
        + cf_f32[:, 3] * w_f32[3]
    ).astype(np.float32)
    base_E = rs_f32[:, 0:1]
    inv_T = rs_f32[:, 1:2]
    valid_2d = np.broadcast_to(cv_f32.reshape(1, -1) > np.float32(0.5), ur_f32.shape)
    dE = (cand_E.reshape(1, -1) - base_E).astype(np.float32)
    expo = np.clip(-dE * inv_T, np.float32(-80.0), np.float32(0.0))
    prob = np.where(valid_2d, np.exp(expo).astype(np.float32), np.float32(0.0))
    acc_cond = valid_2d & ((dE <= np.float32(0.0)) | (ur_f32 < prob))
    accepted = acc_cond.astype(np.float32)
    masked_dE = np.where(acc_cond, dE, np.float32(1.0e9)).astype(np.float32)
    best_idx = np.argmin(masked_dE, axis=1).astype(np.int32)
    best_dE = np.min(masked_dE, axis=1).astype(np.float32)
    return cand_E, dE, prob, accepted, best_idx, best_dE


def _gf_prod_numpy(children: np.ndarray, root: int, mod_p: int) -> np.ndarray:
    arr = (children.astype(np.uint64) + np.uint64(root)) % np.uint64(mod_p)
    acc = np.ones(arr.shape[0], dtype=np.uint64)
    for j in range(arr.shape[1]):
        acc = (acc * arr[:, j]) % np.uint64(mod_p)
    return acc.astype(np.uint32)


def numpy_prefilter_candidates(
    meta_u32: np.ndarray,
    bag_sigs_u32: np.ndarray,
    ch_a_p1: np.ndarray,
    ch_b_p1: np.ndarray,
    ch_a_p2: np.ndarray,
    ch_b_p2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m = np.asarray(meta_u32, dtype=np.uint32)
    bags = np.asarray(bag_sigs_u32, dtype=np.uint32)
    fv_lo, fv_hi = m[:, 0], m[:, 1]
    sc_lo, sc_hi = m[:, 2], m[:, 3]
    sh_lo, sh_hi = m[:, 4], m[:, 5]
    max_params = m[:, 6]
    flags = m[:, 7]

    esc_lo = fv_lo & (~sc_lo)
    esc_hi = fv_hi & (~sc_hi)
    esc_cnt = (_popcount_u32_numpy(esc_lo) + _popcount_u32_numpy(esc_hi)).astype(np.uint32)
    shadow_hit = ((fv_lo & sh_lo) | (fv_hi & sh_hi)) != np.uint32(0)
    fv_overflow = (flags & np.uint32(FLAG_FV_OVERFLOW)) != np.uint32(0)
    scope_ok = fv_overflow | ((esc_cnt <= max_params) & (~shadow_hit))
    not_blocked = (flags & np.uint32(FLAG_FROZEN | FLAG_TABU_DUP | FLAG_FORBIDDEN)) == np.uint32(0)

    a1 = ch_a_p1.data if hasattr(ch_a_p1, "dtype") and not isinstance(ch_a_p1, np.ndarray) else np.asarray(ch_a_p1, dtype=np.uint32)
    b1 = ch_b_p1.data if hasattr(ch_b_p1, "dtype") and not isinstance(ch_b_p1, np.ndarray) else np.asarray(ch_b_p1, dtype=np.uint32)
    a2 = ch_a_p2.data if hasattr(ch_a_p2, "dtype") and not isinstance(ch_a_p2, np.ndarray) else np.asarray(ch_a_p2, dtype=np.uint32)
    b2 = ch_b_p2.data if hasattr(ch_b_p2, "dtype") and not isinstance(ch_b_p2, np.ndarray) else np.asarray(ch_b_p2, dtype=np.uint32)

    fp_a1 = _gf_prod_numpy(a1, AC_ROOT_P1, P1_MOD)
    fp_b1 = _gf_prod_numpy(b1, AC_ROOT_P1, P1_MOD)
    fp_a2 = _gf_prod_numpy(a2, AC_ROOT_P2, P2_MOD)
    fp_b2 = _gf_prod_numpy(b2, AC_ROOT_P2, P2_MOD)

    ac_eq = (fp_a1 == fp_b1) & (fp_a2 == fp_b2)
    need_ac = (flags & np.uint32(FLAG_REQUIRE_AC)) != np.uint32(0)
    ac_ok = (~need_ac) | ac_eq

    legal = (scope_ok & not_blocked & ac_ok).astype(np.uint32)
    ac_match_u32 = ac_eq.astype(np.uint32)
    bag_ov = (
        _popcount_u32_numpy(bags[:, 0] & bags[:, 2])
        + _popcount_u32_numpy(bags[:, 1] & bags[:, 3])
    ).astype(np.uint32)
    return legal, esc_cnt, fp_a1, fp_a2, ac_match_u32, bag_ov


def numpy_replica_exchange_swaps(
    energies_i: np.ndarray,
    energies_j: np.ndarray,
    inv_t_i: np.ndarray,
    inv_t_j: np.ndarray,
    u_rand: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    ei = np.asarray(energies_i, dtype=np.float32)
    ej = np.asarray(energies_j, dtype=np.float32)
    bi = np.asarray(inv_t_i, dtype=np.float32)
    bj = np.asarray(inv_t_j, dtype=np.float32)
    ur = np.asarray(u_rand, dtype=np.float32)
    log_p = np.clip((ei - ej) * (bi - bj), np.float32(-80.0), np.float32(0.0))
    prob = np.exp(log_p).astype(np.float32)
    swapped = ((log_p >= np.float32(0.0)) | (ur < prob)).astype(np.uint32)
    return prob, swapped


# ---------------------------------------------------------------------------
# `@ocompute.omnijit` Cross-Compiled Hardware Kernels

if HAS_OCOMPUTE:
    def _popcount_u32_oc(x):
        x = x - ((x >> 1) & oc.const(0x55555555, oc.u32))
        x = (x & oc.const(0x33333333, oc.u32)) + ((x >> 2) & oc.const(0x33333333, oc.u32))
        x = (x + (x >> 4)) & oc.const(0x0F0F0F0F, oc.u32)
        return (x * oc.const(0x01010101, oc.u32)) >> 24

    @oc.omnijit
    def gpgpu_score_and_select_batch(
        cand_features,
        weights,
        replica_state,
        cand_valid,
        u_rand,
    ):
        """Fused `@oc.omnijit` Batched Energy, Delta-E & Parallel-Tempering Metropolis Kernel."""
        cand_E = (
            cand_features[:, 0] * weights[0]
            + cand_features[:, 1] * weights[1]
            + cand_features[:, 2] * weights[2]
            + cand_features[:, 3] * weights[3]
        )
        B = cand_E.shape[0]
        R = replica_state.shape[0]
        base_E = oc.reshape(replica_state[:, 0], (R, 1))
        inv_T = oc.reshape(replica_state[:, 1], (R, 1))
        valid_2d = oc.broadcast(oc.reshape(cand_valid, (1, B)), (R, B))
        dE = oc.reshape(cand_E, (1, B)) - base_E

        zero = oc.const(0.0, oc.f32)
        half = oc.const(0.5, oc.f32)
        expo = oc.binary("max", oc.binary("min", -dE * inv_T, zero), oc.const(-80.0, oc.f32))
        is_valid = valid_2d > half
        prob = oc.where(is_valid, oc.unary("exp", expo), zero)
        acc_cond = is_valid & ((dE <= zero) | (u_rand < prob))
        accepted = oc.cast(acc_cond, oc.f32)
        masked_dE = oc.where(acc_cond, dE, oc.const(1.0e9, oc.f32))
        best_idx = oc.arg_reduce("argmin", masked_dE, axis=1)
        best_dE = masked_dE.min(axis=1)
        return cand_E, dE, prob, accepted, best_idx, best_dE

    @oc.omnijit
    def gpgpu_prefilter_candidates(
        meta_u32,
        bag_sigs_u32,
        ch_a_p1,
        ch_b_p1,
        ch_a_p2,
        ch_b_p2,
    ):
        """Fused `@oc.omnijit` 64-bit `fv_mask` Scope Legality & Dual-Prime GF(p) AC Pre-Filter."""
        fv_lo, fv_hi = meta_u32[:, 0], meta_u32[:, 1]
        sc_lo, sc_hi = meta_u32[:, 2], meta_u32[:, 3]
        sh_lo, sh_hi = meta_u32[:, 4], meta_u32[:, 5]
        max_params = meta_u32[:, 6]
        flags = meta_u32[:, 7]

        z32 = oc.const(0, oc.u32)
        esc_lo = fv_lo & (~sc_lo)
        esc_hi = fv_hi & (~sc_hi)
        esc_cnt = _popcount_u32_oc(esc_lo) + _popcount_u32_oc(esc_hi)
        shadow_hit = ((fv_lo & sh_lo) | (fv_hi & sh_hi)) != z32
        fv_overflow = (flags & oc.const(FLAG_FV_OVERFLOW, oc.u32)) != z32
        scope_ok = fv_overflow | ((esc_cnt <= max_params) & (~shadow_hit))
        not_blocked = (flags & oc.const(FLAG_FROZEN | FLAG_TABU_DUP | FLAG_FORBIDDEN, oc.u32)) == z32

        r1 = oc.const(AC_ROOT_P1, GF_P1)
        r2 = oc.const(AC_ROOT_P2, GF_P2)
        fp_a1 = oc.reduce("mul", ch_a_p1 + r1, axis=1)
        fp_b1 = oc.reduce("mul", ch_b_p1 + r1, axis=1)
        fp_a2 = oc.reduce("mul", ch_a_p2 + r2, axis=1)
        fp_b2 = oc.reduce("mul", ch_b_p2 + r2, axis=1)

        ac_eq = (fp_a1 == fp_b1) & (fp_a2 == fp_b2)
        need_ac = (flags & oc.const(FLAG_REQUIRE_AC, oc.u32)) != z32
        ac_ok = (~need_ac) | ac_eq

        legal = oc.cast(scope_ok & not_blocked & ac_ok, oc.u32)
        ac_match_u32 = oc.cast(ac_eq, oc.u32)
        bag_ov = (
            _popcount_u32_oc(bag_sigs_u32[:, 0] & bag_sigs_u32[:, 2])
            + _popcount_u32_oc(bag_sigs_u32[:, 1] & bag_sigs_u32[:, 3])
        )
        return legal, esc_cnt, fp_a1, fp_a2, ac_match_u32, bag_ov

    @oc.omnijit
    def gpgpu_ac_pairwise_matrix(ch_p1, ch_p2):
        """Fused `@oc.omnijit` pairwise K x K AC-equivalence matrix over dual-prime GF(p)."""
        K = ch_p1.shape[0]
        r1 = oc.const(AC_ROOT_P1, GF_P1)
        r2 = oc.const(AC_ROOT_P2, GF_P2)
        fp1 = oc.reduce("mul", ch_p1 + r1, axis=1)
        fp2 = oc.reduce("mul", ch_p2 + r2, axis=1)
        eq1 = oc.reshape(fp1, (K, 1)) == oc.reshape(fp1, (1, K))
        eq2 = oc.reshape(fp2, (K, 1)) == oc.reshape(fp2, (1, K))
        return fp1, fp2, oc.cast(eq1 & eq2, oc.u32)

    @oc.omnijit
    def gpgpu_replica_exchange_swaps(energies_i, energies_j, inv_t_i, inv_t_j, u_rand):
        """Fused `@oc.omnijit` Parallel-Tempering Metropolis replica-exchange swap kernel."""
        zero = oc.const(0.0, oc.f32)
        raw = (energies_i - energies_j) * (inv_t_i - inv_t_j)
        log_p = oc.binary("max", oc.binary("min", raw, zero), oc.const(-80.0, oc.f32))
        prob = oc.unary("exp", log_p)
        swapped = oc.cast((raw >= zero) | (u_rand < prob), oc.u32)
        return prob, swapped
else:
    gpgpu_score_and_select_batch = None  # type: ignore
    gpgpu_prefilter_candidates = None  # type: ignore
    gpgpu_ac_pairwise_matrix = None  # type: ignore
    gpgpu_replica_exchange_swaps = None  # type: ignore


# ---------------------------------------------------------------------------
# Unified Dispatch Wrappers (Hardware `@oc.omnijit` or NumPy Fallback)

def run_prefilter_candidates(
    batch: CandidateBatchSoA,
    *,
    via: str = "auto",
    use_ocompute: bool = True,
):
    """Execute `gpgpu_prefilter_candidates` on `via` (or NumPy fallback) and return a Witness."""
    if HAS_OCOMPUTE and use_ocompute and via != "numpy":
        ca1 = oc.array(batch.ac_children_a_p1, GF_P1)
        cb1 = oc.array(batch.ac_children_b_p1, GF_P1)
        ca2 = oc.array(batch.ac_children_a_p2, GF_P2)
        cb2 = oc.array(batch.ac_children_b_p2, GF_P2)
        fn = gpgpu_prefilter_candidates if via == "auto" else gpgpu_prefilter_candidates.on(via)
        return fn(batch.meta_u32, batch.bag_sigs_u32, ca1, cb1, ca2, cb2)

    t0 = time.perf_counter()
    val = numpy_prefilter_candidates(
        batch.meta_u32,
        batch.bag_sigs_u32,
        batch.ac_children_a_p1,
        batch.ac_children_b_p1,
        batch.ac_children_a_p2,
        batch.ac_children_b_p2,
    )
    dt = time.perf_counter() - t0
    rec = (oc.Record.new if HAS_OCOMPUTE else FallbackRecord)(
        id="numpy-prefilter",
        parents=(),
        stage="numpy_prefilter_candidates",
        target="numpy",
        label="numpy-fallback",
        device="cpu-numpy",
        precision="u32+gf",
        wall_s=dt,
        kernel_s=dt,
    ) if not HAS_OCOMPUTE else oc.Record.new(
        parents=(),
        stage="numpy_prefilter_candidates",
        target="numpy",
        label="numpy-fallback",
        device="cpu-numpy",
        precision="u32+gf",
        wall_s=dt,
        kernel_s=dt,
    )
    cls = oc.Witness if HAS_OCOMPUTE else FallbackWitness
    return cls(val, (rec,))


B_CAP_FOR_CPU_CJIT = 96

def run_score_and_select_batch(
    cand_features: np.ndarray,
    cfg: Config,
    replica_energies: Sequence[float] | np.ndarray,
    replica_temps: Sequence[float] | np.ndarray,
    cand_valid: np.ndarray,
    u_rand: np.ndarray,
    *,
    via: str = "auto",
    use_ocompute: bool = True,
):
    """Execute `gpgpu_score_and_select_batch` on `via` (or NumPy fallback) and return a Witness."""
    weights = np.array([cfg.w_tokens, 1.0, cfg.w_nesting, cfg.w_decl], dtype=np.float32)
    e_arr = np.asarray(replica_energies, dtype=np.float32).reshape(-1)
    t_arr = np.maximum(np.asarray(replica_temps, dtype=np.float32).reshape(-1), np.float32(1e-6))
    replica_state = np.ascontiguousarray(np.column_stack([e_arr, np.float32(1.0) / t_arr]), dtype=np.float32)
    cf_f32 = np.ascontiguousarray(cand_features, dtype=np.float32)
    cv_f32 = np.ascontiguousarray(cand_valid, dtype=np.float32)
    ur_f32 = np.ascontiguousarray(u_rand, dtype=np.float32)

    if HAS_OCOMPUTE and use_ocompute and via != "numpy":
        fn = gpgpu_score_and_select_batch if via == "auto" else gpgpu_score_and_select_batch.on(via)
        return fn(cf_f32, weights, replica_state, cv_f32, ur_f32)

    t0 = time.perf_counter()
    val = numpy_score_and_select_batch(cf_f32, weights, replica_state, cv_f32, ur_f32)
    dt = time.perf_counter() - t0
    if HAS_OCOMPUTE:
        rec = oc.Record.new(
            parents=(),
            stage="numpy_score_and_select_batch",
            target="numpy",
            label="numpy-fallback",
            device="cpu-numpy",
            precision="f32",
            wall_s=dt,
            kernel_s=dt,
        )
        return oc.Witness(val, (rec,))
    rec = FallbackRecord(
        id="numpy-score",
        parents=(),
        stage="numpy_score_and_select_batch",
        target="numpy",
        label="numpy-fallback",
        device="cpu-numpy",
        precision="f32",
        wall_s=dt,
        kernel_s=dt,
    )
    return FallbackWitness(val, (rec,))


def gpgpu_have_groups(d: Decl, *, via: str = "auto", use_ocompute: bool = True) -> list[list[int]]:
    """Group top-level `have`s of `d` modulo variable renaming & AC on GPU via `@oc.omnijit`."""
    lines = d.tactic_lines()
    if lines is None:
        return []
    vars_map = _var_types(d)
    haves = parse_haves(lines)
    valid_indices: list[int] = []
    rows_p1: list[np.ndarray] = []
    rows_p2: list[np.ndarray] = []

    for k, h in enumerate(haves):
        if h.binders:
            continue
        packed = pack_ac_statement_factors(h.type, vars_map)
        if packed is None:
            continue
        valid_indices.append(k)
        rows_p1.append(packed[0])
        rows_p2.append(packed[1])

    if not valid_indices:
        return []
    ch_p1 = np.ascontiguousarray(np.vstack(rows_p1), dtype=np.uint32)
    ch_p2 = np.ascontiguousarray(np.vstack(rows_p2), dtype=np.uint32)

    if HAS_OCOMPUTE and use_ocompute and via != "numpy":
        fn = gpgpu_ac_pairwise_matrix if via == "auto" else gpgpu_ac_pairwise_matrix.on(via)
        _, _, adj = fn(oc.array(ch_p1, GF_P1), oc.array(ch_p2, GF_P2)).value
    else:
        fp1 = _gf_prod_numpy(ch_p1, AC_ROOT_P1, P1_MOD)
        fp2 = _gf_prod_numpy(ch_p2, AC_ROOT_P2, P2_MOD)
        adj = ((fp1[:, None] == fp1[None, :]) & (fp2[:, None] == fp2[None, :])).astype(np.uint32)

    seen = set()
    groups: list[list[int]] = []
    for i in range(len(valid_indices)):
        if i in seen:
            continue
        grp = [valid_indices[j] for j in range(i, len(valid_indices)) if int(adj[i, j]) == 1]
        for j in range(i, len(valid_indices)):
            if int(adj[i, j]) == 1:
                seen.add(j)
        groups.append(grp)
    return groups


def cross_compile_oleaner_dialects(
    batch_size: int = 256,
    num_replicas: int = 8,
    dialects: Sequence[str] = ("metal", "c", "cuda", "wgsl", "js"),
) -> dict[str, dict[str, str]]:
    """Lower oLeaner's `@oc.omnijit` kernels to Metal MSL, ISO C, CUDA, WebGPU WGSL, and JS."""
    if not HAS_OCOMPUTE:
        raise RuntimeError("ocompute is required for cross_compile_oleaner_dialects")
    from ocompute.codegen import lower  # type: ignore

    cf_arr = np.zeros((batch_size, 4), dtype=np.float32)
    w_arr = np.array([1.0, 1.0, 4.0, 0.0], dtype=np.float32)
    rs_arr = np.ones((num_replicas, 2), dtype=np.float32)
    cv_arr = np.ones(batch_size, dtype=np.float32)
    ur_arr = np.zeros((num_replicas, batch_size), dtype=np.float32)
    g_score = gpgpu_score_and_select_batch.graph(cf_arr, w_arr, rs_arr, cv_arr, ur_arr)

    meta = np.zeros((batch_size, 8), dtype=np.uint32)
    bags = np.zeros((batch_size, 4), dtype=np.uint32)
    ca1 = oc.array(np.full((batch_size, MAX_AC_CHILDREN), PAD_CHILD_P1, dtype=np.uint32), GF_P1)
    cb1 = oc.array(np.full((batch_size, MAX_AC_CHILDREN), PAD_CHILD_P1, dtype=np.uint32), GF_P1)
    ca2 = oc.array(np.full((batch_size, MAX_AC_CHILDREN), PAD_CHILD_P2, dtype=np.uint32), GF_P2)
    cb2 = oc.array(np.full((batch_size, MAX_AC_CHILDREN), PAD_CHILD_P2, dtype=np.uint32), GF_P2)
    g_pref = gpgpu_prefilter_candidates.graph(meta, bags, ca1, cb1, ca2, cb2)

    compiled: dict[str, dict[str, str]] = {"score_and_select": {}, "prefilter_candidates": {}}
    for dialect in dialects:
        p_s = lower(g_score, dialect)
        compiled["score_and_select"][dialect] = p_s.header + "\n" + "\n".join(k.source for k in p_s.kernels())
        p_p = lower(g_pref, dialect)
        compiled["prefilter_candidates"][dialect] = p_p.header + "\n" + "\n".join(k.source for k in p_p.kernels())
    return compiled
