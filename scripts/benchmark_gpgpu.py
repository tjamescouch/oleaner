#!/usr/bin/env python3
"""Benchmark oLeaner Python baseline vs. `@ocompute.omnijit` Apple M3 Ultra Metal GPGPU + Cluster Lean 4.

Measures:
  1. Hot inner-loop pre-filter (`fv_mask` + AC multiset fingerprint) + Parallel-Tempering
     `Delta-E` & Metropolis throughput (`candidates/sec` and `replica-evaluations/sec`)
     comparing pure Python (`energy.py` + `normal.shape` + `math.exp`) vs. `ocompute`
     `cpu-c-jit` vs. `ocompute` `metal-jit` on Apple M3 Ultra GPU.
  2. End-to-end real Lean 4 (`~/.elan/bin/lean`) kernel-checked proof annealing on
     scrambled `examples/Rev.lean` (`E_start = 273.0`, best found `231.0`), comparing
     sequential Python `Annealer` + `FileChecker` against `GPGPUAnnealer(via="metal")`
     + 4-worker `ClusterKernelChecker` returning a verified `ocompute.Witness[LeanFile]`.
     The two sides differ in worker count (1 vs 4), so this does not isolate the GPU.
"""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from annealer.anneal import Annealer
from annealer.checker import FileChecker
from annealer.cluster_dispatch import ClusterKernelChecker, anneal_gpgpu_cluster
from annealer.config import Config
from annealer.energy import energy
from annealer.gpgpu import (
    FLAG_REQUIRE_AC,
    HAS_OCOMPUTE,
    MAX_AC_CHILDREN,
    PAD_CHILD_P1,
    PAD_CHILD_P2,
    CandidateBatchSoA,
    pack_ac_statement_factors,
    pack_candidate_batch_soa,
    pack_proof_soa,
    run_prefilter_candidates,
    run_score_and_select_batch,
)
from annealer.moves import Move, enumerate_moves
from annealer.normal import shape as normal_shape
from annealer.proof import LeanFile
from annealer.scramble import scramble


def bench_inner_loop(B: int = 4096, R: int = 64, rounds: int = 20) -> dict:
    cfg = Config()
    sumsq = LeanFile.parse((ROOT / "examples" / "SumSq.lean").read_text())
    soa = pack_proof_soa(sumsq, cfg)
    base_moves = enumerate_moves(sumsq, cfg.tactics + ["linarith", "ring", "positivity"], set(), "sum_sq_ge")
    tiled_moves = [base_moves[i % len(base_moves)] for i in range(B)]
    batch = pack_candidate_batch_soa(sumsq, soa, sumsq, "sum_sq_ge", tiled_moves, cfg)

    rng = np.random.default_rng(7)
    rep_E = rng.uniform(100.0, 220.0, size=R).astype(np.float32)
    rep_T = np.geomspace(0.2, 6.0, R).astype(np.float32)
    u_rand = rng.uniform(0.01, 0.99, size=(R, B)).astype(np.float32)

    # 1) Pure Python baseline (scalar energy.py + normal.shape AC check + R-replica Metropolis loop)
    py_cands = [c if c is not None else sumsq for c in batch.candidates[:256]]
    stmts_a = ["2 * (a * b) ≤ a ^ 2 + b ^ 2", "c * a * 2 ≤ c ^ 2 + a ^ 2"]
    vars_set = {"a", "b", "c"}
    py_rng = random.Random(7)

    t0 = time.perf_counter()
    for c in py_cands:
        e_val = energy(c, cfg).total
        _ = normal_shape(stmts_a[0], vars_set) == normal_shape(stmts_a[1], vars_set)
        for r_idx in range(R):
            de = e_val - float(rep_E[r_idx])
            _acc = de <= 0.0 or py_rng.random() < math.exp(max(-80.0, -de / float(rep_T[r_idx])))
    py_dt_256 = time.perf_counter() - t0
    py_cands_per_s = 256.0 / py_dt_256
    py_rep_evals_per_s = (256.0 * R) / py_dt_256

    results = {
        "batch_B": B,
        "replicas_R": R,
        "python_scalar": {
            "candidates_per_sec": round(py_cands_per_s, 1),
            "replica_evals_per_sec": round(py_rep_evals_per_s, 1),
        },
    }

    for backend in ("numpy", "cpu", "metal"):
        if backend in ("cpu", "metal") and not HAS_OCOMPUTE:
            continue
        # Warmup JIT compile
        w_p = run_prefilter_candidates(batch, via=backend)
        valid_f32 = w_p.value[0].astype(np.float32)
        w_s = run_score_and_select_batch(batch.cand_features, cfg, rep_E, rep_T, valid_f32, u_rand, via=backend)

        t1 = time.perf_counter()
        for _ in range(rounds):
            wp = run_prefilter_candidates(batch, via=backend)
            vf = wp.value[0].astype(np.float32)
            ws = run_score_and_select_batch(batch.cand_features, cfg, rep_E, rep_T, vf, u_rand, via=backend)
        dt = (time.perf_counter() - t1) / rounds
        cands_s = B / dt
        rep_evals_s = (B * R) / dt
        results[backend] = {
            "device": ws.provenance[0].device if ws.provenance else backend,
            "label": ws.provenance[0].label if ws.provenance else backend,
            "latency_ms": round(dt * 1e3, 3),
            "candidates_per_sec": round(cands_s, 1),
            "replica_evals_per_sec": round(rep_evals_s, 1),
            "speedup_vs_python_x": round(cands_s / py_cands_per_s, 1),
        }

    return results


def bench_end_to_end_real_lean4() -> dict:
    lean_bin = shutil.which("lean") or os.path.expanduser("~/.elan/bin/lean")
    orig = LeanFile.parse((ROOT / "examples" / "Rev.lean").read_text())

    # Scramble once using real Lean 4
    boot_checker = FileChecker(None, timeout=60.0)
    boot_checker.cmd = [lean_bin]
    scrambled = scramble(orig, "rev_rev", boot_checker, verbose=lambda *_: None)
    boot_checker.close()
    e_init = energy(scrambled, Config()).total

    # 1) Sequential Python Annealer + single real Lean 4 FileChecker
    cfg_py = Config(steps=160, seed=0, polish_budget=40)
    fc = FileChecker(None, timeout=60.0)
    fc.cmd = [lean_bin]
    t0 = time.perf_counter()
    a_py = Annealer(scrambled.clone(), "rev_rev", fc, cfg_py)
    best_py = a_py.run()
    py_wall = time.perf_counter() - t0
    fc.close()

    # 2) Apple M3 Ultra Metal GPGPU Parallel-Tempering + 4-worker ClusterKernelChecker
    cfg_gpu = Config(steps=160, seed=0, polish_budget=40)
    cc = ClusterKernelChecker(None, workers=4, timeout=60.0, lean_cmd=[lean_bin])
    t1 = time.perf_counter()
    w_gpu = anneal_gpgpu_cluster(
        scrambled.clone(),
        "rev_rev",
        cc,
        cfg_gpu,
        via="metal" if HAS_OCOMPUTE else "numpy",
        num_replicas=4,
        top_k_check=3,
        max_epochs=14,
    )
    gpu_wall = time.perf_counter() - t1
    te = w_gpu.trust_evidence
    cc.close()

    return {
        "lean_binary": lean_bin,
        "scrambled_energy": e_init,
        "python_sequential": {
            "wall_seconds": round(py_wall, 2),
            "final_energy": round(a_py.best_E, 1),
            "proposed_candidates": a_py.stats.proposed,
            "kernel_calls": fc.calls,
            "candidates_per_sec": round(a_py.stats.proposed / py_wall, 2),
            "final_theorems": best_py.names(),
        },
        "m3_ultra_metal_cluster": {
            "wall_seconds": round(gpu_wall, 2),
            "final_energy": round(te.final_energy, 1),
            "witness_trust": w_gpu.trust,
            "trust_status": te.status,
            "gpu_candidates_scored": te.gpu_candidates_scored,
            "gpu_prefilter_pruned": te.gpu_prefilter_pruned,
            "kernel_calls": te.kernel_checks,
            "cache_hits": te.cache_hits,
            "replica_swaps": te.replica_swaps,
            "effective_candidates_per_sec": round(te.gpu_candidates_scored / gpu_wall, 2),
            "wall_speedup_x": round(py_wall / max(gpu_wall, 1e-6), 2),
            "candidate_throughput_multiplier_x": round(
                (te.gpu_candidates_scored / gpu_wall) / max(a_py.stats.proposed / py_wall, 1e-6), 2
            ),
            "final_theorems": w_gpu.value.names(),
        },
    }


def main():
    print("=== 1. INNER-LOOP KERNEL BENCHMARK (B=4096 candidates x R=64 PT replicas) ===")
    inner = bench_inner_loop(B=4096, R=64, rounds=20)
    print(json.dumps(inner, indent=2))
    print("\n=== 2. END-TO-END REAL LEAN 4 (~/.elan/bin/lean) ANNEALING BENCHMARK ===")
    e2e = bench_end_to_end_real_lean4()
    print(json.dumps(e2e, indent=2))


if __name__ == "__main__":
    main()
