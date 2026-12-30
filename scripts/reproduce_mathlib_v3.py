#!/usr/bin/env python3
from __future__ import annotations

import concurrent.futures as cf
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

UPGRADED_OLEANER = Path("/tmp/oleaner-receipt-push")
OCOMPUTE_SRC = Path("/Users/jamescouch/dev/ocompute-lead/src")
BUCKMASTER_ROOT = Path("/Users/jamescouch/dev/navier-stokes-buckmaster")
BUCKMASTER_LEAN = BUCKMASTER_ROOT / "lean"
UPSTREAM_SHA = "ad53419de079eb8f95f60313473374624a348546"
REPL_BIN = Path("/Users/jamescouch/dev/lean-repl-v4.33.1/.lake/build/bin/repl")
OUT_DIR = Path("/tmp/oleaner_v3_bench_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

for p in (UPGRADED_OLEANER, OCOMPUTE_SRC):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from annealer.anneal import check_invariants
from annealer.checker import ReplChecker
from annealer.cluster_dispatch import ClusterKernelChecker, GPGPUAnnealer
from annealer.config import Config
from annealer.energy import energy
from annealer.proof import LeanFile
from annealer.syntax import tokens


def post_progress(payload: dict) -> None:
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:8788/api/progress",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=2.0).read()
    except Exception:
        pass


SHARED_HEADER = "import Mathlib\n"
t_boot = time.time()
print("Booting 4x shared Mathlib4 ReplChecker workers IN PARALLEL...", flush=True)
with cf.ThreadPoolExecutor(max_workers=4) as boot_pool:
    repl_workers = list(boot_pool.map(
        lambda _: ReplChecker(BUCKMASTER_LEAN, SHARED_HEADER, REPL_BIN, timeout=30.0, init_timeout=90.0, max_heartbeats=None),
        range(4),
    ))
print(f"Booted 4x shared ReplChecker pool in {time.time() - t_boot:.2f}s!", flush=True)

TARGETS = [
    ("Breakdown/Cert/SupBoundReal.lean", "MATHLIB4 // SUPBOUNDREAL (ABI-STRICT)", 10, 260),
    ("Breakdown/Spectral/ProjectionAlgebra.lean", "MATHLIB4 // PROJECTION ALGEBRA (ABI-STRICT)", 8, 220),
    ("Breakdown/Uniqueness/RegAprioriAuxMildPart2.lean", "MATHLIB4 // REGAPRIORI MILD PART 2 (ABI-STRICT)", 8, 220),
]

summary = []
lake_bin = os.path.expanduser("~/.elan/bin/lake")

try:
    for rel_path, label, epochs, polish_budget in TARGETS:
        print(f"\n==================== {rel_path} ====================", flush=True)
        orig_src = subprocess.check_output(
            ["git", "-C", str(BUCKMASTER_ROOT), "show", f"{UPSTREAM_SHA}:lean/{rel_path}"],
            text=True,
        )
        assert orig_src.startswith(SHARED_HEADER), f"Unexpected header on {rel_path}"
        lf_orig = LeanFile.parse(orig_src)
        assert lf_orig.render() == orig_src

        pub_decls = [d for d in lf_orig.decls() if "private" not in d.prefix.split()]
        target_thm = pub_decls[-1].name

        cfg = Config.load(UPGRADED_OLEANER / "examples" / "mathlib.toml")
        cfg.tactics = [
            "rfl", "omega", "norm_num", "ring", "abel", "positivity",
            "gcongr", "linarith", "simp", "nlinarith", "simp_all",
        ]
        cfg.automation_cost.update({"abel": 1.5, "gcongr": 1.5, "field_simp": 1.5})
        cfg.t_start = 3.5
        cfg.t_end = 0.2
        cfg.protect_public = True
        cfg.steps = epochs * 8
        cfg.polish_budget = polish_budget
        cfg.replicas = 4
        cfg.top_k_check = 4
        cfg.workers = 4
        cfg.via = "metal"
        cfg.seed = 42

        eb0 = energy(lf_orig, cfg)
        e0 = round(eb0.total, 2)
        tok0 = len(tokens(orig_src))
        lines0 = len(orig_src.splitlines())
        print(f"START: lines={lines0}, tokens={tok0}, E={e0}, public_exports={[d.name for d in pub_decls]}", flush=True)

        series = [e0, e0]
        post_progress({
            "title": label,
            "e_start": e0,
            "e_best": e0,
            "step": 0,
            "max_steps": epochs + 20,
            "series": list(series),
            "status": "Y-AXIS ZEROED · LEAN 4.33.1 KERNEL ACTIVE",
        })

        stem = Path(rel_path).stem
        cache_file = OUT_DIR / f".cache_{stem}_v3b.json"
        seed_cache = Path("/Users/jamescouch/dev/lean-annealer-gpgpu/examples/navier_stokes_upstream") / f".cache_{stem}.json"
        if seed_cache.exists() and not cache_file.exists():
            shutil.copy2(seed_cache, cache_file)
        log_file = OUT_DIR / f"{stem}_v3_anneal.jsonl"
        if log_file.exists():
            log_file.unlink()

        cluster_checker = ClusterKernelChecker(
            BUCKMASTER_LEAN,
            workers=4,
            timeout=30.0,
            cache_path=cache_file,
            worker_checkers=repl_workers,
        )
        t0 = time.perf_counter()
        base_chk = cluster_checker.check(orig_src)
        assert base_chk.ok, f"Baseline failed: {base_chk.errors}"

        engine = GPGPUAnnealer(
            lf_orig,
            target_thm,
            cluster_checker,
            cfg,
            via="metal",
            num_replicas=4,
            top_k_check=4,
            swap_interval=3,
            use_ocompute=True,
            log_path=log_file,
        )

        for ep in range(epochs):
            ok = engine.step_epoch(ep, epochs)
            series.append(round(engine.best_E, 2))
            print(f"  [EPOCH {ep+1}/{epochs}] best_E={engine.best_E:.1f} (calls={cluster_checker.calls}, hits={cluster_checker.hits})", flush=True)
            post_progress({
                "title": label,
                "e_start": e0,
                "e_best": round(engine.best_E, 2),
                "step": ep + 1,
                "max_steps": epochs + 20,
                "series": list(series),
                "status": "Y-AXIS ZEROED · METROPOLIS + GPU PRE-FILTER",
            })
            if not ok:
                break

        print("--- Running dE-sorted zero-temperature polish ---", flush=True)
        engine.polish()
        cluster_checker.cache.save()

        if log_file.exists():
            for ln in log_file.read_text().splitlines():
                ev = json.loads(ln)
                if ev.get("event") == "polish":
                    series.append(round(float(ev["E"]), 2))
                    print(f"  [POLISH ACCEPT] {ev['move']} -> E={ev['E']} (dE={ev['dE']})", flush=True)
        series.append(round(engine.best_E, 2))

        comp_lf = engine.best
        comp_src = comp_lf.render()
        eb1 = energy(comp_lf, cfg)
        e1 = round(eb1.total, 2)
        tok1 = len(tokens(comp_src))
        lines1 = len(comp_src.splitlines())
        wall_s = round(time.perf_counter() - t0, 2)

        post_progress({
            "title": label,
            "e_start": e0,
            "e_best": e1,
            "step": len(series),
            "max_steps": len(series),
            "series": list(series),
            "status": f"VERIFIED LEAN 4.33.1 · {lines0}->{lines1} LINES (-{((lines0-lines1)/lines0*100):.1f}%)",
        })

        inv_err = check_invariants(lf_orig, comp_lf, target_thm, cfg)
        assert inv_err is None, f"Invariant violation: {inv_err}"
        for pd in pub_decls:
            cd = comp_lf.get(pd.name)
            assert cd is not None and cd.signature == pd.signature

        ns_matches = re.findall(r"^namespace\s+(\S+)", orig_src, flags=re.M)
        ns_prefix = (ns_matches[-1] + ".") if ns_matches else ""
        ax_lines = "\n".join(f"#print axioms {ns_prefix}{pd.name}" for pd in pub_decls)
        witness_file = OUT_DIR / f"{stem}_v3_witness.lean"
        comp_file = OUT_DIR / f"{stem}_v3_compacted.lean"
        orig_file = OUT_DIR / f"{stem}_v3_original.lean"
        diff_file = OUT_DIR / f"{stem}_v3.diff"

        orig_file.write_text(orig_src)
        comp_file.write_text(comp_src)
        witness_file.write_text(comp_src + "\n\n" + ax_lines + "\n")
        udiff = "".join(difflib.unified_diff(
            orig_src.splitlines(keepends=True),
            comp_src.splitlines(keepends=True),
            fromfile=f"a/lean/{rel_path}",
            tofile=f"b/lean/{rel_path}",
        ))
        diff_file.write_text(udiff)

        r_lean = subprocess.run([lake_bin, "env", "lean", str(witness_file)], cwd=str(BUCKMASTER_LEAN), capture_output=True, text=True)
        print("STANDALONE LAKE ENV LEAN EXIT:", r_lean.returncode, flush=True)
        print("RAW AXIOM OUTPUT:\n" + r_lean.stdout.strip(), flush=True)
        if r_lean.stderr.strip():
            print("RAW STDERR:\n" + r_lean.stderr.strip(), flush=True)
        assert r_lean.returncode == 0 and "sorry" not in (r_lean.stdout + r_lean.stderr).lower()

        rec = {
            "module": rel_path,
            "lines_before": lines0,
            "lines_after": lines1,
            "lines_pct": round((lines0 - lines1) / lines0 * 100, 2),
            "tokens_before": tok0,
            "tokens_after": tok1,
            "tokens_pct": round((tok0 - tok1) / tok0 * 100, 2),
            "energy_before": e0,
            "energy_after": e1,
            "energy_pct": round((e0 - e1) / e0 * 100, 2),
            "series": series,
            "wall_s": wall_s,
            "kernel_stdout": r_lean.stdout.strip(),
            "public_exports_verified": [pd.name for pd in pub_decls],
        }
        summary.append(rec)
        print("RESULT:", json.dumps(rec, indent=2), flush=True)
finally:
    for rw in repl_workers:
        try:
            rw.close()
        except Exception:
            pass

(OUT_DIR / "v3_summary.json").write_text(json.dumps(summary, indent=2))
print("\n=== ALL V3 BENCHMARKS COMPLETE ===", flush=True)
