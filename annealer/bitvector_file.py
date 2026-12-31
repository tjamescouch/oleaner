r"""Proof-irrelevance simultaneous multi-theorem bitvector compactor and deletion baseline.

Mathematical foundation (Selection Calculus & Lean 4 Proof Irrelevance):
  In Lean 4, any two proofs h_1, h_2 : P of a proposition P : Prop are propositionally
  proof-irrelevant to downstream declarations whose types depend only on T : P's signature.

  Paired TeX & SEL formulation:
    TeX:  x^* = \arg\min_{x \in \{0,1\}^M} \sum_{i=1}^M E(d_i(x_i))  \quad \text{s.t. } \mathrm{Kern}(f(x)) = \mathrm{ok}
    SEL:  best = @ sum_i E(decl(i, ?x[i]))  where kernel_ok(render(?x)) == 1

  Instead of O(M * K) sequential single-edit Lean invocations across M theorems in a file,
  we propose one candidate body reduction per theorem simultaneously (an M-bit state vector),
  invoke `lean --json` once per wave, attribute JSON diagnostic line spans `[pos.line, endPos.line]`
  to individual declaration line spans `[s_i, e_i]`, lock every passing bit immediately, and
  re-enumerate candidate moves on newly compacted declarations so reductions compound across waves.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .config import CORE_TACTICS, Config
from .energy import compressed_energy, energy
from .moves import enumerate_moves
from .proof import Decl, LeanFile
from .syntax import strip_comments, tokens

JsonLineChecker = Callable[[str], tuple[bool, set[int], str]]

IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_']*")
ADJ_RW_RE = re.compile(
    r"^([ \t]*)(·[ \t]+)?rw \[([^\n\]]+)\]\n\1(?:  )?rw \[([^\n\]]+)\][ \t]*$",
    flags=re.M,
)
ATTR_SKIP_RE = re.compile(
    r"@\[[^\]]*(?:simp|ext|norm_cast|push_cast|aesop|measurability|continuity|fun_prop|positivity|instance|coe|elab|macro|app_unexpander)"
)
RW_SHOW_RE = re.compile(
    r"^([ \t]*)have[ \t]+([A-Za-z0-9_']+)[ \t]*:[ \t]*([^\n:=]+?)[ \t]*:=[ \t]*by\n"
    r"([ \t]+[^\n]+(?:\n[ \t]+[^\n]+)?)\n"
    r"\1(rwa?|simp(?:[ \t]+only)?)[ \t]*\[([^\n\]]*)\b\2\b([^\n\]]*)\]",
    flags=re.M,
)


@dataclass
class BitvectorCompactionResult:
    source: str
    accepted_moves: list[str] = field(default_factory=list)
    kernel_calls: int = 0
    saved_lines: int = 0
    saved_tokens: int = 0
    saved_lzma_bytes: int = 0
    energy_before: float = 0.0
    energy_after: float = 0.0


def make_lean_json_checker(
    cwd: str | Path,
    work_dir: str | Path | None = None,
    lake_bin: str = "lake",
    use_lake_env: bool = True,
    timeout: float = 60.0,
) -> JsonLineChecker:
    """Build a `JsonLineChecker` executing `[lake env] lean --json` with bounded BLAS/OMP threads."""
    cwd_p = Path(cwd)
    tmp_dir = Path(work_dir) if work_dir is not None else cwd_p

    def _check(src_text: str) -> tuple[bool, set[int], str]:
        env = {
            **os.environ,
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "VECLIB_MAXIMUM_THREADS": "2",
        }
        tmp_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_p = tempfile.mkstemp(prefix="_BitVecCheck_", suffix=".lean", dir=str(tmp_dir))
        os.close(fd)
        try:
            Path(tmp_p).write_text(src_text)
            cmd = [lake_bin, "env", "lean", "--json", tmp_p] if use_lake_env else ["lean", "--json", tmp_p]
            proc = subprocess.run(
                cmd,
                cwd=str(cwd_p),
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
            err_lines: set[int] = set()
            has_sorry = False
            for ln in proc.stdout.splitlines():
                ln_s = ln.strip()
                if not ln_s.startswith("{"):
                    continue
                try:
                    msg = json.loads(ln_s)
                except Exception:
                    continue
                sev = msg.get("severity")
                data = msg.get("data", "")
                pos = msg.get("pos") or {}
                end_pos = msg.get("endPos") or pos
                l1 = int(pos.get("line") or 1)
                l2 = max(l1, int(end_pos.get("line") or l1))
                if "uses 'sorry'" in data or "declaration uses 'sorry'" in data:
                    has_sorry = True
                    err_lines.update(range(l1, l2 + 1))
                if sev == "error":
                    err_lines.update(range(l1, l2 + 1))
            ok = (proc.returncode == 0) and (not err_lines) and (not has_sorry)
            if proc.returncode != 0 and not err_lines:
                err_lines.add(-1)
            return ok, err_lines, (proc.stdout + proc.stderr)[-1200:]
        except subprocess.TimeoutExpired:
            return False, {-1}, "timeout"
        finally:
            Path(tmp_p).unlink(missing_ok=True)

    return _check



def _decl_is_private(d: Decl) -> bool:
    if hasattr(d, "is_private"):
        val = getattr(d, "is_private")
        return bool(val() if callable(val) else val)
    if hasattr(d, "is_public"):
        val = getattr(d, "is_public")
        return not bool(val() if callable(val) else val)
    return bool(re.search(r"\bprivate\b", strip_comments(d.prefix)))


def render_with_decl_line_spans(lf: LeanFile) -> tuple[str, dict[str, tuple[int, int]]]:
    """Render `lf` and return 1-based inclusive `(start_line, end_line)` spans for every `Decl`."""
    parts: list[str] = []
    spans: dict[str, tuple[int, int]] = {}
    cur_line = 1
    for c in lf.chunks:
        txt = c.render() if isinstance(c, Decl) else c
        n_nl = txt.count("\n")
        if isinstance(c, Decl):
            core = txt.rstrip("\n")
            spans[c.name] = (cur_line, cur_line + core.count("\n"))
        parts.append(txt)
        cur_line += n_nl
    return "".join(parts), spans


def peephole_candidates(d: Decl) -> list[tuple[str, str]]:
    """Algebraic & syntactic peephole reductions (`merge_adj_rw`, `unwrap_by_exact`, `inline_rw_show`)."""
    out: list[tuple[str, str]] = []
    b0 = d.body

    # 1. Merge consecutive `rw [a]\n  rw [b]` -> `rw [a, b]`
    b_rw = b0
    changed_rw = False
    while True:
        nb, cnt = ADJ_RW_RE.subn(
            lambda m: f"{m.group(1)}{m.group(2) or ''}rw [{m.group(3)}, {m.group(4)}]",
            b_rw,
        )
        if cnt == 0:
            break
        b_rw = nb
        changed_rw = True
    if changed_rw and len(tokens(b_rw)) < len(tokens(b0)):
        out.append(("merge_adj_rw", b_rw))

    # 2. Unwrap single-step `:= by\n  exact term` -> `:= term`
    if d.is_tactic():
        tl = d.tactic_lines()
        if tl:
            nonempty = [ln.strip() for ln in tl if ln.strip()]
            if len(nonempty) == 1 and nonempty[0].startswith("exact ") and "\n" not in nonempty[0]:
                out.append(("unwrap_by_exact", " " + nonempty[0][6:].strip()))

    # 3. Inline single-use `have e : LHS = RHS := by p` directly into `rw [(show LHS = RHS by p)]`
    if d.is_tactic():
        clean_b = strip_comments(b0)
        for m in RW_SHOW_RE.finditer(b0):
            h_name = m.group(2)
            uses = re.findall(r"(?<![A-Za-z0-9_'.])" + re.escape(h_name) + r"(?![A-Za-z0-9_'])", clean_b)
            if len(uses) == 2:
                p_steps = "; ".join(ln.strip() for ln in m.group(4).splitlines() if ln.strip())
                if "·" not in p_steps and "|" not in p_steps and len(tokens(p_steps)) <= 8:
                    show_term = f"(show {m.group(3).strip()} by {p_steps})"
                    rep = f"{m.group(1)}{m.group(5)} [{m.group(6)}{show_term}{m.group(7)}]"
                    nb = b0[: m.start()] + rep + b0[m.end() :]
                    if len(tokens(nb)) < len(tokens(b0)):
                        out.append((f"inline_rw_show({h_name})", nb))
    return out


def candidate_bodies_for_decl(
    d_orig: Decl,
    tactics: list[str],
) -> list[tuple[int, str, str]]:
    """Enumerate signature-preserving body reductions for `d_orig`, ordered by structural priority then token drop."""
    lf_single = LeanFile.parse(d_orig.render())
    parsed_d = lf_single.get(d_orig.name)
    if parsed_d is None:
        return []

    orig_toks = len(tokens(parsed_d.body))
    seen_bodies = {parsed_d.body}
    cands: list[tuple[int, str, str]] = []

    for desc, nb in peephole_candidates(parsed_d):
        dt = len(tokens(nb)) - orig_toks
        if dt < 0 and nb not in seen_bodies:
            seen_bodies.add(nb)
            cands.append((dt, desc, nb))

    mvs = enumerate_moves(lf_single, tactics, set(), parsed_d.name, protect_public=True)
    for mv in mvs:
        if mv.target != parsed_d.name or mv.kind in (
            "extract_have",
            "generalize",
            "delete_decl",
            "inline_decl",
            "dedup",
        ):
            continue
        res = mv.apply(lf_single)
        if res is None:
            continue
        cf_file, _ = res
        if len(cf_file.decls()) != 1:
            continue
        cd = cf_file.get(parsed_d.name)
        if cd is None or cd.signature != parsed_d.signature:
            continue
        nb = cd.body
        if nb in seen_bodies:
            continue
        dt = len(tokens(nb)) - orig_toks
        if dt < 0:
            seen_bodies.add(nb)
            tier = (
                0
                if mv.kind in ("delete_have", "delete_step", "inline_have", "unalias")
                else (1 if mv.kind != "automate_decl" else 2)
            )
            cands.append((tier * 1000 + dt, mv.describe(), nb))

    cands.sort(key=lambda x: x[0])
    return cands


def compact_lean_file_bitvector(
    src_text: str,
    checker: JsonLineChecker,
    cfg: Config | None = None,
    max_rounds: int = 8,
    forbidden: list[str] | None = None,
) -> BitvectorCompactionResult:
    """Simultaneously compact all declarations in `src_text` while keeping 100% of declaration names and signatures intact."""
    cfg = cfg or Config()
    forb = set(forbidden if forbidden is not None else cfg.forbidden)
    lf = LeanFile.parse(src_text)
    e0 = energy(lf, cfg).total
    lz0 = compressed_energy(lf)
    if lf.render() != src_text or not lf.decls():
        return BitvectorCompactionResult(source=src_text, energy_before=e0, energy_after=e0)

    tactics = list(cfg.tactics or CORE_TACTICS)
    queues: dict[str, list[tuple[int, str, str]]] = {
        d.name: candidate_bodies_for_decl(d, tactics) for d in lf.decls()
    }
    if not any(queues.values()):
        return BitvectorCompactionResult(source=src_text, energy_before=e0, energy_after=e0)

    orig_sigs = [(d.keyword, d.name, d.signature, _decl_is_private(d)) for d in lf.decls()]
    accepted: list[str] = []
    calls = 0

    for _rnd in range(max_rounds):
        proposals: dict[str, tuple[str, str]] = {}
        for d in lf.decls():
            q = queues.get(d.name) or []
            while q:
                _sc, desc, nb = q[0]
                if any(tok in forb for tok in tokens(nb)):
                    q.pop(0)
                    continue
                proposals[d.name] = (desc, nb)
                break
        if not proposals:
            break

        trial = lf.clone()
        for d in trial.decls():
            if d.name in proposals:
                d.body = proposals[d.name][1]

        trial_src, spans = render_with_decl_line_spans(trial)
        calls += 1
        ok, err_lines, _raw = checker(trial_src)
        unattributed = any(
            not any(s_l <= el <= e_l for s_l, e_l in spans.values())
            for el in err_lines
        )
        if -1 in err_lines or unattributed:
            first_d = next(iter(proposals))
            queues[first_d].pop(0)
            continue

        for d in lf.decls():
            if d.name not in proposals:
                continue
            s_l, e_l = spans[d.name]
            failed = any(s_l <= el <= e_l for el in err_lines)
            if not failed:
                desc, nb = proposals[d.name]
                d.body = nb
                accepted.append(f"{d.name}:{desc}")
                queues[d.name] = candidate_bodies_for_decl(d, tactics)
            else:
                queues[d.name].pop(0)

        if ok and all(not queues.get(d.name) for d in lf.decls()):
            break

    if not accepted:
        return BitvectorCompactionResult(
            source=src_text,
            kernel_calls=calls,
            energy_before=e0,
            energy_after=e0,
        )

    # Hard ABI + kernel verification gate: zero declarations added/removed/retyped, zero kernel errors!
    assert [(d.keyword, d.name, d.signature, _decl_is_private(d)) for d in lf.decls()] == orig_sigs
    final_src = lf.render()
    calls += 1
    ok_final, _, _ = checker(final_src)
    if not ok_final:
        return BitvectorCompactionResult(
            source=src_text,
            kernel_calls=calls,
            energy_before=e0,
            energy_after=e0,
        )

    e1 = energy(lf, cfg).total
    lz1 = compressed_energy(lf)
    return BitvectorCompactionResult(
        source=final_src,
        accepted_moves=accepted,
        kernel_calls=calls,
        saved_lines=len(src_text.splitlines()) - len(final_src.splitlines()),
        saved_tokens=len(tokens(src_text)) - len(tokens(final_src)),
        saved_lzma_bytes=lz0 - lz1,
        energy_before=e0,
        energy_after=e1,
    )


def deletion_baseline_bitvector(
    src_text: str,
    checker: JsonLineChecker,
    protect_public: bool = True,
    protected_names: set[str] | None = None,
    downstream_idents: set[str] | None = None,
) -> tuple[str, list[str], int]:
    """Compute the verified dead-lemma deletion baseline (Variant B in NEXT_TEST_PROTOCOL.md).

    Walks declarations reverse-topologically within `src_text`, identifies unused lemmas
    (respecting `protect_public`, `protected_names`, global attributes, and `downstream_idents`),
    and verifies batch removal with fallback if an implicit reference exists.
    Returns `(new_source, removed_decl_names, kernel_calls)`.
    """
    lf = LeanFile.parse(src_text)
    if lf.render() != src_text or not lf.decls():
        return src_text, [], 0

    prot = set(protected_names or set())
    down = set(downstream_idents or set())
    used_later: set[str] = set()
    candidates: list[str] = []

    for c in reversed(lf.chunks):
        if isinstance(c, Decl):
            short = c.name.split(".")[-1]
            has_attr = bool(ATTR_SKIP_RE.search(c.prefix)) or c.keyword not in ("theorem", "lemma")
            is_prot = (
                (protect_public and not _decl_is_private(c))
                or (c.name in prot)
                or (short in prot)
                or (c.name in down)
                or (short in down)
            )
            if (not has_attr) and (not is_prot) and (short not in used_later) and (c.name not in used_later):
                candidates.append(c.name)
            else:
                used_later |= set(IDENT_RE.findall(strip_comments(c.prefix + " " + c.signature + " " + c.body)))
        else:
            used_later |= set(IDENT_RE.findall(strip_comments(c)))

    if not candidates:
        return src_text, [], 0

    calls = 0

    def _try_drop(drop_set: set[str]) -> tuple[bool, str]:
        nonlocal calls
        kept = [c for c in lf.chunks if not (isinstance(c, Decl) and c.name in drop_set)]
        cand_src = "".join(c.render() if isinstance(c, Decl) else c for c in kept)
        calls += 1
        ok, _, _ = checker(cand_src)
        return ok, cand_src

    ok_all, all_src = _try_drop(set(candidates))
    if ok_all:
        return all_src, list(reversed(candidates)), calls

    removed: set[str] = set()
    best_src = src_text
    for name in candidates:
        trial_set = removed | {name}
        ok_one, one_src = _try_drop(trial_set)
        if ok_one:
            removed = trial_set
            best_src = one_src
    ordered_removed = [d.name for d in lf.decls() if d.name in removed]
    return best_src, ordered_removed, calls
