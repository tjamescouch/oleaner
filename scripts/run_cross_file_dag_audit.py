"""Reproducible Stage-2 Cross-File Import-DAG Audit & Multi-File Lean 4 Kernel Receipt Driver.

Audits:
  1. `tristanbuckmaster/navier-stokes` (`2,271` modules @ `ad53419de079eb8f95f60313473374624a348546`)
  2. `Breakdown.Uniqueness.Space` Stage-1 sub-DAG (`249` modules)
  3. `openai/NavierStokesAndEuler` (`2,659` modules, when checkout present)
  4. End-to-end multi-file Lean 4.33.1 + Mathlib4 kernel & `#print axioms` verification on an
     8-module `Breakdown.Uniqueness` sub-DAG slice (`protect_public = True`).
"""
from __future__ import annotations

import dataclasses
import difflib
import io
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from annealer.cross_file_dag import (
    ImportDAG,
    LeanMultiFileVerifier,
    audit_corpus_cross_file_dag,
    compact_repository_cross_file,
)

BUCK_COMMIT = "ad53419de079eb8f95f60313473374624a348546"
BUCK_REPO = Path("/Users/jamescouch/dev/navier-stokes-buckmaster")
STAGE1_LEAN = Path("/Users/jamescouch/dev/buckmaster-stage1-uniqueness/lean")
OPENAI_REPO = Path("/Users/jamescouch/dev/navier-stokes-openai")

FROZEN_BUCKMASTER = frozenset({
    "Challenge",
    "FractionalChallenge",
    "CertificateChallenge",
    "CoerciveChallenge",
    "ExtendedCertificateChallenge",
    "ExtendedCoerciveChallenge",
    "FractionalCertificateChallenge",
    "FractionalCellSystemChallenge",
    "CellLayerChallenge",
    "Breakdown.Defs",
})


def load_buckmaster_pristine() -> dict[str, str]:
    raw = subprocess.check_output(["git", "-C", str(BUCK_REPO), "archive", BUCK_COMMIT, "lean"])
    files: dict[str, str] = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.endswith(".lean"):
                mod = m.name[len("lean/") : -len(".lean")].replace("/", ".")
                extracted = tf.extractfile(m)
                if extracted is not None:
                    files[mod] = extracted.read().decode("utf-8")
    return files


def load_openai_corpus() -> tuple[dict[str, str], str]:
    sha = subprocess.check_output(["git", "-C", str(OPENAI_REPO), "rev-parse", "HEAD"], text=True).strip()
    raw = subprocess.check_output(["git", "-C", str(OPENAI_REPO), "archive", sha])
    files: dict[str, str] = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.endswith(".lean") and not m.name.startswith("."):
                mod = m.name[: -len(".lean")].replace("/", ".")
                extracted = tf.extractfile(m)
                if extracted is not None:
                    files[mod] = extracted.read().decode("utf-8")
    return files, sha


def main() -> None:
    results: dict[str, object] = {}

    t0 = time.time()
    buck_files = load_buckmaster_pristine()
    print(f"[1/4] Loaded {len(buck_files)} Buckmaster modules in {time.time() - t0:.2f}s", flush=True)

    t1 = time.time()
    buck_audit = audit_corpus_cross_file_dag(
        buck_files,
        protect_public=True,
        respect_layering=True,
        frozen_modules=FROZEN_BUCKMASTER,
        min_tokens=12,
    )
    print(
        f"[1/4] Buckmaster 2,271-file audit done in {time.time() - t1:.2f}s: "
        f"edges={buck_audit.import_edge_count}, depth={buck_audit.max_dag_depth}, "
        f"hoistable={buck_audit.hoistable_clusters_total}, est_saved_toks={buck_audit.total_estimated_hoistable_token_savings}",
        flush=True,
    )
    results["buckmaster_full_2271"] = {
        "commit": BUCK_COMMIT,
        **dataclasses.asdict(buck_audit),
    }

    t2 = time.time()
    full_dag = ImportDAG(buck_files)
    sub249_mods = sorted(full_dag.ancestors("Breakdown.Uniqueness.Space"))
    sub249_files = {m: buck_files[m] for m in sub249_mods}
    sub_audit = audit_corpus_cross_file_dag(
        sub249_files,
        protect_public=True,
        respect_layering=True,
        frozen_modules=FROZEN_BUCKMASTER,
        min_tokens=12,
    )
    print(
        f"[2/4] Uniqueness 249-file sub-DAG audit done in {time.time() - t2:.2f}s: "
        f"edges={sub_audit.import_edge_count}, depth={sub_audit.max_dag_depth}, "
        f"hoistable={sub_audit.hoistable_clusters_total}, est_saved_toks={sub_audit.total_estimated_hoistable_token_savings}",
        flush=True,
    )
    results["buckmaster_uniqueness_249"] = dataclasses.asdict(sub_audit)

    if OPENAI_REPO.exists():
        t3 = time.time()
        oai_files, oai_sha = load_openai_corpus()
        oai_audit = audit_corpus_cross_file_dag(
            oai_files,
            protect_public=True,
            respect_layering=True,
            min_tokens=12,
        )
        print(
            f"[3/4] OpenAI NavierStokesAndEuler {len(oai_files)}-file audit done in {time.time() - t3:.2f}s: "
            f"edges={oai_audit.import_edge_count}, depth={oai_audit.max_dag_depth}, "
            f"hoistable={oai_audit.hoistable_clusters_total}, est_saved_toks={oai_audit.total_estimated_hoistable_token_savings}",
            flush=True,
        )
        results["openai_navier_stokes_2659"] = {
            "commit": oai_sha,
            **dataclasses.asdict(oai_audit),
        }

    # 4. Real Lean 4.33.1 + Mathlib4 Multi-File Kernel + `#print axioms` Verification on Navier-Stokes Slice
    t4 = time.time()
    slice_mods = [
        "Breakdown.Uniqueness.RegToolkit",
        "Breakdown.Uniqueness.RegLocalAuxSymm",
        "Breakdown.Uniqueness.RegLocalAuxCurvePart1",
        "Breakdown.Uniqueness.RegLocalAuxCurvePart4",
        "Breakdown.Uniqueness.RegLocalAuxCurvePart5",
        "Breakdown.Uniqueness.RegEmbedAux",
        "Breakdown.Uniqueness.RegEmbed",
        "Breakdown.Uniqueness.RegIdentifyAuxDivFree",
    ]
    slice_sources = {m: buck_files[m] for m in slice_mods}
    verifier = LeanMultiFileVerifier(
        lake_project_dir=STAGE1_LEAN,
        lean_options=("-DautoImplicit=false", "-DmaxSynthPendingDepth=3"),
        timeout=120.0,
    )
    summary = compact_repository_cross_file(
        slice_sources,
        verifier=verifier,
        protect_public=True,
        respect_layering=True,
        frozen_modules=frozenset({"Breakdown.Uniqueness.RegToolkit"}),
        min_tokens=12,
        max_hoists=10,
    )
    diffs: dict[str, str] = {}
    for m, after_txt in sorted(summary.sources.items()):
        before_txt = slice_sources.get(m, "")
        if before_txt != after_txt:
            diff_lines = list(
                difflib.unified_diff(
                    before_txt.splitlines(),
                    after_txt.splitlines(),
                    fromfile=f"a/{m.replace('.', '/')}.lean",
                    tofile=f"b/{m.replace('.', '/')}.lean",
                    lineterm="",
                )
            )
            diffs[m] = "\n".join(diff_lines)

    # Run a final consolidated `#print axioms` check across EVERY public theorem in ALL touched modules!
    from annealer.cross_file_dag import _decl_is_private, scan_module_context

    touched_mods = sorted(diffs)
    all_pub_fqns: list[tuple[str, str]] = []
    for m in touched_mods:
        if m in slice_sources:
            ctx = scan_module_context(m, slice_sources[m])
            for d in ctx.lean_file.decls():
                if not _decl_is_private(d):
                    all_pub_fqns.append((m, ctx.fqn_of(d.name)))

    ok_b_all, ax_b_all, msg_b = verifier.compile_and_extract_axioms(slice_sources, touched_mods, all_pub_fqns)
    ok_a_all, ax_a_all, msg_a = verifier.compile_and_extract_axioms(
        summary.sources, sorted(set(touched_mods) | set(summary.synthesized_modules)), all_pub_fqns
    )
    assert ok_b_all and ok_a_all, f"final consolidated axiom check failed: {msg_b} / {msg_a}"
    assert ax_b_all == ax_a_all, f"axiom mismatch: {ax_b_all} vs {ax_a_all}"

    print(
        f"[4/4] Real Lean 4.33.1 + Mathlib4 8-file sub-DAG verification done in {time.time() - t4:.2f}s: "
        f"committed={len(summary.committed_outcomes)}, saved_tokens={summary.total_saved_tokens}, "
        f"saved_lines={summary.total_saved_lines}, public_theorems_axiom_verified={len(ax_a_all)}",
        flush=True,
    )
    results["navier_stokes_kernel_verified_slice"] = {
        "modules": slice_mods,
        "committed": [
            {
                "cluster_id": o.cluster_id,
                "host_module": o.host_module,
                "is_synthesized_module": o.is_synthesized_module,
                "hoisted_fqn": o.hoisted_fqn,
                "saved_tokens": o.saved_tokens,
                "saved_lines": o.saved_lines,
                "saved_energy": o.saved_energy,
                "saved_file_lzma_bytes": o.saved_file_lzma_bytes,
                "saved_joint_lzma_bytes": o.saved_joint_lzma_bytes,
            }
            for o in summary.committed_outcomes
        ],
        "rejected": [
            {"cluster_id": r.cluster_id, "reason": r.reason}
            for r in summary.rejected_outcomes
        ],
        "total_saved_tokens": summary.total_saved_tokens,
        "total_saved_lines": summary.total_saved_lines,
        "total_saved_energy": summary.total_saved_energy,
        "total_saved_file_lzma_bytes": summary.total_saved_file_lzma_bytes,
        "total_saved_joint_lzma_bytes": summary.total_saved_joint_lzma_bytes,
        "verified_public_axioms": {k: list(v) for k, v in sorted(ax_a_all.items())},
        "diffs": diffs,
    }

    out_path = ROOT / "verification" / "stage2_cross_file_dag_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out_path}", flush=True)


if __name__ == "__main__":
    main()
