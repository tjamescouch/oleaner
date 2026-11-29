"""Description-length energy for a proof file.

E = w_tokens * (tokens in all theorems)
  + sum of automation-call surcharges
  + w_nesting * sum over haves of nesting depth (+1 per have, so deep is costly)
  + w_decl * number of theorems

Only theorem chunks count; defs/imports are constant across the run.

The design intent: glue that automation can close gets collapsed into cheap
automation calls; reused facts get extracted (paying their header once,
saving every duplicate); what remains as explicit, non-automated proof text
is the residue we actually want to look at.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import Config
from .proof import LeanFile, iter_have_depths
from .syntax import tokens


@dataclass
class EnergyBreakdown:
    tokens: float
    automation: float
    nesting: float
    decls: float

    @property
    def total(self) -> float:
        return self.tokens + self.automation + self.nesting + self.decls


def energy(f: LeanFile, cfg: Config) -> EnergyBreakdown:
    tok = auto = nest = 0.0
    n = 0
    for d in f.decls():
        n += 1
        ts = tokens(d.signature + " " + d.body)
        tok += len(ts) + 2  # keyword + name
        for t in ts:
            auto += cfg.automation_cost.get(t, 0.0)
        lines = d.tactic_lines()
        if lines is not None:
            for _h, depth in iter_have_depths(lines):
                nest += depth + 1
    return EnergyBreakdown(cfg.w_tokens * tok, auto, cfg.w_nesting * nest, cfg.w_decl * n)
