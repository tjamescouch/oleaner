"""Simulated annealing over kernel-valid proofs, with layer-by-layer freezing.

Invariants enforced on every candidate, before the kernel is even asked:
  * the target theorem still exists with a byte-identical (ws-normalized) statement
  * no forbidden tokens (sorry, axiom, native_decide, ...) appear in any theorem
  * all non-theorem chunks (imports, defs, ...) are unchanged
Then the Lean kernel must accept the whole file.

Freezing ("layer by layer"): proposals are drawn from moves not yet tried in
the current state (a tabu list that resets whenever any move is accepted).
A decl whose entire move neighbourhood has been tried without an accepted
change -- and which has had at least `freeze_after` attempts -- is frozen:
no further moves target it, though other proofs may still use it. Stable
lemmas lock in first, like a solved cube layer, and the remaining search
concentrates on what is still moving. When every decl is frozen, or no
untried move remains, the run stops early.

Metropolis-rejected moves stay eligible for retry (they can pass by chance at
the current temperature); kernel/invariant rejections are deterministic for a
given state and are never retried until the state changes.
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

from .checker import Checker
from .config import Config
from .energy import energy
from .moves import Move, enumerate_moves
from .proof import Decl, LeanFile
from .syntax import ident_re


@dataclass
class Stats:
    proposed: int = 0
    inapplicable: int = 0
    invariant_rejects: int = 0
    kernel_rejects: int = 0
    metropolis_rejects: int = 0
    accepted: int = 0
    by_kind: dict = field(default_factory=dict)

    def bump(self, kind: str, outcome: str) -> None:
        self.by_kind.setdefault(kind, {}).setdefault(outcome, 0)
        self.by_kind[kind][outcome] += 1


class InvariantError(Exception):
    pass


def check_invariants(orig: LeanFile, cand: LeanFile, target: str, cfg: Config) -> str | None:
    t0, t1 = orig.get(target), cand.get(target)
    if t1 is None:
        return "target removed"
    if t0.statement_key() != t1.statement_key():
        return "target statement changed"
    if cfg.protect_public or cfg.protected_names:
        must_keep = set(cfg.protected_names)
        for d0 in orig.decls():
            if (cfg.protect_public and "private" not in d0.prefix.split()) or (d0.name in must_keep):
                d1 = cand.get(d0.name)
                if d1 is None or d0.statement_key() != d1.statement_key():
                    return f"protected theorem {d0.name} removed or changed"
    raw0 = [c for c in orig.chunks if not isinstance(c, Decl)]
    raw1 = [c for c in cand.chunks if not isinstance(c, Decl)]
    if raw0 != raw1:
        return "non-theorem chunks changed"
    for d in cand.decls():
        text = d.prefix + d.signature + d.body
        for bad in cfg.forbidden:
            if ident_re(bad).search(text):
                return f"forbidden token {bad!r} in {d.name}"
    return None


class Annealer:
    def __init__(self, start: LeanFile, target: str, checker: Checker, cfg: Config,
                 proposer=None, log_path: Path | None = None):
        if start.get(target) is None:
            raise ValueError(f"target theorem {target!r} not found")
        self.orig = start
        self.state = start
        self.target = target
        self.checker = checker
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.proposer = proposer          # optional LLM proposer
        self.frozen: set[str] = set()
        self.tried: dict[str, dict[str, str]] = {}
        self.attempts: dict[str, int] = {}
        self.stats = Stats()
        self.log_path = log_path
        self._log = open(log_path, "w") if log_path else None
        self.E = energy(start, cfg).total
        self.best, self.best_E = start, self.E
        self.history: list[dict] = []
        self.restarts = 0
        self.reheats = 0

    # -------------------------------------------------------------------
    def temperature(self, step: int) -> float:
        n = max(1, self.cfg.steps - 1)
        return self.cfg.t_start * (self.cfg.t_end / self.cfg.t_start) ** (step / n)

    def _emit(self, rec: dict) -> None:
        self.history.append(rec)
        if self._log:
            self._log.write(json.dumps(rec) + "\n")
            self._log.flush()

    def _record(self, mv: Move, outcome: str) -> None:
        """Remember a non-accepted outcome for `mv` in the current state."""
        self.tried.setdefault(mv.target, {})[mv.describe()] = outcome
        self.attempts[mv.target] = self.attempts.get(mv.target, 0) + 1
        self.stats.bump(mv.kind, outcome)

    def _maybe_freeze(self, moves: list[Move]) -> None:
        by_decl: dict[str, set[str]] = {}
        for m in moves:
            by_decl.setdefault(m.target, set()).add(m.describe())
        for d in self.state.decls():
            if d.name in self.frozen:
                continue
            todo = by_decl.get(d.name, set())
            tried = self.tried.get(d.name, {})
            if todo <= set(tried) and self.attempts.get(d.name, 0) >= min(self.cfg.freeze_after, len(todo)):
                self.frozen.add(d.name)
                self._emit({"event": "freeze", "decl": d.name, "attempts": self.attempts.get(d.name, 0)})

    def propose(self) -> Move | None:
        if self.proposer is not None and self.rng.random() < self.cfg.llm_prob:
            mv = self.proposer.propose(self.state, self.target, self.frozen, self.rng)
            if mv is not None:
                return mv
        moves = enumerate_moves(self.state, self.cfg.tactics, self.frozen, self.target, False, (set(self.cfg.protected_names) | ({d.name for d in self.orig.decls() if "private" not in d.prefix.split()} if self.cfg.protect_public else set())))
        self._maybe_freeze(moves)
        moves = [m for m in moves if m.target not in self.frozen]
        fresh = [m for m in moves if m.describe() not in self.tried.get(m.target, {})]
        if fresh:
            return self.rng.choice(fresh)
        retry = [m for m in moves if self.tried.get(m.target, {}).get(m.describe()) == "metropolis"]
        return self.rng.choice(retry) if retry else None

    def step(self, i: int) -> bool:
        """One annealing step. Returns False when there is nothing left to try."""
        T = self.temperature(i)
        mv = self.propose()
        if mv is None:
            return False
        self.stats.proposed += 1
        res = mv.apply(self.state)
        rec = {"step": i, "T": round(T, 4), "move": mv.describe()}
        if res is None:
            self.stats.inapplicable += 1
            self._record(mv, "inapplicable")
            return True
        cand, touched = res
        why = check_invariants(self.orig, cand, self.target, self.cfg)
        if why:
            self.stats.invariant_rejects += 1
            self._record(mv, "invariant")
            self._emit({**rec, "outcome": "invariant", "why": why})
            return True
        r = self.checker.check(cand.render())
        if not r.ok:
            self.stats.kernel_rejects += 1
            self._record(mv, "kernel")
            self._emit({**rec, "outcome": "kernel", "error": (r.errors or [""])[0][:300]})
            return True
        E2 = energy(cand, self.cfg).total
        dE = E2 - self.E
        if dE <= 0 or self.rng.random() < math.exp(-dE / max(T, 1e-9)):
            self.state, self.E = cand, E2
            self.stats.accepted += 1
            self.stats.bump(mv.kind, "accepted")
            self.tried.clear()
            for n in touched:
                self.attempts[n] = 0
                self.frozen.discard(n)
            if E2 < self.best_E:
                self.best, self.best_E = cand, E2
            self._emit({**rec, "outcome": "accepted", "dE": round(dE, 2), "E": round(E2, 2),
                        "decls": self.state.names()})
        else:
            self.stats.metropolis_rejects += 1
            self._record(mv, "metropolis")
            self._emit({**rec, "outcome": "metropolis", "dE": round(dE, 2)})
        return True

    def _restart_from_best(self, i: int) -> bool:
        """Out of moves early: jump back to the best state, unfreeze, keep going."""
        if self.restarts >= self.cfg.max_restarts or self.best is self.state:
            return False
        self.restarts += 1
        self.state, self.E = self.best, self.best_E
        self.tried.clear()
        self.frozen.clear()
        self.attempts.clear()
        self._emit({"event": "restart_from_best", "step": i, "E": round(self.E, 2)})
        return True

    def _reheat_from_best(self, i: int) -> bool:
        # Basin-hopping: explode best state across lemma boundaries to escape wrong-factoring local minima.
        if self.reheats >= self.cfg.reheat_cycles:
            return False
        from .explode import explode
        melted = explode(self.best.clone(), self.target, checker=self.checker)
        why = check_invariants(self.orig, melted, self.target, self.cfg)
        if why is None and not self.checker.check(melted.render()).ok:
            why = "melted proof rejected by the checker"
        if why:
            self._emit({"event": "reheat_skipped", "step": i, "why": why})
            return False
        self.reheats += 1
        self.state = melted
        self.E = energy(melted, self.cfg).total
        self.tried.clear()
        self.frozen.clear()
        self.attempts.clear()
        self._emit({"event": "reheat_explode", "step": i, "cycle": self.reheats, "E": round(self.E, 2)})
        return True

    def polish(self) -> None:
        """Zero-temperature descent from the best state: take any strictly improving
        move until a full pass over all moves (frozen decls included) finds none.
        Guarantees cheap cleanups get applied to what we actually return."""
        state, E = self.best, self.best_E
        calls = 0
        improved = True
        while improved and calls < self.cfg.polish_budget:
            improved = False
            moves = enumerate_moves(state, self.cfg.tactics, set(), self.target, False, (set(self.cfg.protected_names) | ({d.name for d in self.orig.decls() if "private" not in d.prefix.split()} if self.cfg.protect_public else set())))
            cur_eb = energy(state, self.cfg)
            scored_cands = []
            for mv in moves:
                res = mv.apply(state)
                if res is None:
                    continue
                cand, _ = res
                eb2 = energy(cand, self.cfg)
                E2 = eb2.total
                if E2 >= E - 1e-9:
                    continue          # only strict improvements; skip the kernel call
                if check_invariants(self.orig, cand, self.target, self.cfg):
                    continue
                scored_cands.append((E2, mv, cand))
            scored_cands.sort(key=lambda item: (0 if item[1].kind in {"delete_have","delete_step","inline_have","unalias","dedup","delete_decl"} else (1 if item[1].kind != "automate_decl" else 2), item[0]))
            for E2, mv, cand in scored_cands:
                if calls >= self.cfg.polish_budget:
                    break
                calls += 1
                if self.checker.check(cand.render()).ok:
                    self._emit({"event": "polish", "move": mv.describe(), "dE": round(E2 - E, 2), "E": round(E2, 2)})
                    state, E = cand, E2
                    improved = True
                    break
        self.best, self.best_E = state, E

    def run(self, progress=None) -> LeanFile:
        t0 = time.time()
        for i in range(self.cfg.steps):
            if not self.step(i):
                if self._restart_from_best(i) or self._reheat_from_best(i):
                    continue
                self._emit({"event": "exhausted", "step": i})
                break
            if progress and i % 10 == 0:
                progress(i, self)
            live = {d.name for d in self.state.decls()} - self.frozen
            if not live:
                if self._restart_from_best(i) or self._reheat_from_best(i):
                    continue
                self._emit({"event": "all_frozen", "step": i})
                break
        self.polish()
        self._emit({"event": "done", "seconds": round(time.time() - t0, 1),
                    "best_E": round(self.best_E, 2), "stats": self.stats.__dict__,
                    "kernel_calls": self.checker.calls, "cache_hits": self.checker.hits})
        self.checker.cache.save()   # caller owns the checker (may reuse it)
        if self._log:
            self._log.close()
        return self.best
