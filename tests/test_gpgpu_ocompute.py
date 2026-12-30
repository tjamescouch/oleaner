"""Tests for oLeaner `@ocompute.omnijit` GPGPU cross-compilation, cluster dispatch, and real Lean 4 Witness verification."""
from __future__ import annotations

import http.server
import json
import math
import os
import shutil
import socketserver
import threading
from pathlib import Path

import numpy as np
import pytest

from annealer.anneal import check_invariants
from annealer.checker import MockChecker
from annealer.cluster_dispatch import (
    ClusterKernelChecker,
    GPGPUAnnealer,
    LanLeanNode,
    OBorgCollectiveClient,
    OffLanDispatchError,
    anneal_gpgpu_cluster,
    validate_lan_host,
    validate_lan_url,
    wrap_verified_proof_witness,
)
from annealer.config import Config
from annealer.energy import energy
from annealer.gpgpu import (
    AC_ROOT_P1,
    AC_ROOT_P2,
    FLAG_FROZEN,
    FLAG_FV_OVERFLOW,
    FLAG_REQUIRE_AC,
    HAS_OCOMPUTE,
    MAX_AC_CHILDREN,
    P1_MOD,
    P2_MOD,
    PAD_CHILD_P1,
    PAD_CHILD_P2,
    CandidateBatchSoA,
    cross_compile_oleaner_dialects,
    gpgpu_have_groups,
    pack_candidate_batch_soa,
    pack_proof_soa,
    run_prefilter_candidates,
    run_score_and_select_batch,
)
from annealer.moves import Move, enumerate_moves, have_groups
from annealer.proof import LeanFile
from annealer.scramble import scramble

from toy_oracle import oracle

ROOT = Path(__file__).resolve().parent.parent
REV = (ROOT / "examples" / "Rev.lean").read_text()
SUMSQ = (ROOT / "examples" / "SumSq.lean").read_text()
STRESS = ROOT / "examples" / "stress"
LEMMAS = ["app_nil_left", "rev_single", "app_nil", "app_assoc", "rev_app", "rev_rev"]
LEAN_BIN = shutil.which("lean") or os.path.expanduser("~/.elan/bin/lean")


def _metal_available() -> bool:
    if not HAS_OCOMPUTE:
        return False
    try:
        import mlx.core as mx  # type: ignore
        return bool(mx.metal.is_available())
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 1. SoA Packing & Incremental Candidate Energy Agreement with `energy.py`

@pytest.mark.parametrize(
    "rel_path,target",
    [
        ("examples/Rev.lean", "rev_rev"),
        ("examples/SumSq.lean", "sum_sq_ge"),
        ("examples/stress/L1_commuted.lean", "L1"),
        ("examples/stress/L2_mixed_proofs.lean", "L2"),
        ("examples/stress/L3_intro_vars.lean", "L3"),
        ("examples/stress/L4_hypotheses.lean", "L4"),
        ("examples/stress/L5_compound_terms.lean", "L5"),
    ],
)
def test_proof_soa_and_incremental_candidate_energy_match_python(rel_path: str, target: str):
    cfg = Config(w_decl=1.5)
    f = LeanFile.parse((ROOT / rel_path).read_text())
    soa = pack_proof_soa(f, cfg)

    assert soa.num_nodes >= len(f.decls()) + 1
    assert soa.op_id.dtype == np.uint32
    assert soa.fv_mask.dtype == np.uint64
    assert soa.fv_u32.shape == (soa.num_nodes, 2)
    assert soa.child_hashes.shape == (soa.num_nodes, MAX_AC_CHILDREN)

    ref_E = energy(f, cfg).total
    assert soa.energy_total(cfg) == pytest.approx(ref_E, abs=1e-5)

    moves = enumerate_moves(f, cfg.tactics + ["linarith", "ring", "positivity"], set(), target)
    batch = pack_candidate_batch_soa(f, soa, f, target, moves, cfg)
    w_np = run_score_and_select_batch(
        batch.cand_features,
        cfg,
        [ref_E],
        [2.0],
        np.ones(batch.batch_size, dtype=np.float32),
        np.full((1, batch.batch_size), 0.5, dtype=np.float32),
        via="numpy",
    )
    cand_E_vec = w_np.value[0]
    for idx, cand in enumerate(batch.candidates):
        if cand is not None:
            exact = energy(cand, cfg).total
            assert float(cand_E_vec[idx]) == pytest.approx(exact, abs=1e-3), batch.moves[idx].describe()


# ---------------------------------------------------------------------------
# 2. Multi-Dialect Shader/Kernel Lowering (Metal MSL, ISO C, CUDA, WebGPU WGSL, JS)

@pytest.mark.skipif(not HAS_OCOMPUTE, reason="ocompute not available")
def test_cross_compile_all_five_hardware_dialects():
    compiled = cross_compile_oleaner_dialects(batch_size=128, num_replicas=4)
    assert set(compiled.keys()) == {"score_and_select", "prefilter_candidates"}

    for kernel_group in ("score_and_select", "prefilter_candidates"):
        dmap = compiled[kernel_group]
        assert set(dmap.keys()) == {"metal", "c", "cuda", "wgsl", "js"}
        assert "thread_position_in_grid" in dmap["metal"]
        assert "void k1(" in dmap["c"]
        assert '__global__ void' in dmap["cuda"]
        assert "@compute @workgroup_size(64)" in dmap["wgsl"]
        assert "for (let gid = lo; gid < hi; gid++)" in dmap["js"]

    # Confirm prime-field GF(p) modular helper lowered cleanly into WGSL & Metal
    assert "fn gf_mul(" in compiled["prefilter_candidates"]["wgsl"]
    assert "uint gf_mul(" in compiled["prefilter_candidates"]["metal"]


# ---------------------------------------------------------------------------
# 3. Bit & Value Equivalence: Python vs NumPy vs CPU C-JIT vs M3 Ultra Metal vs Sharded

@pytest.mark.skipif(not HAS_OCOMPUTE, reason="ocompute not available")
def test_score_and_select_equivalence_cpu_metal_and_sharded():
    rng = np.random.default_rng(2026)
    cfg = Config(w_tokens=1.0, w_nesting=4.0, w_decl=0.5)
    B, R = 1024, 16
    cand_features = rng.uniform(5.0, 200.0, size=(B, 4)).astype(np.float32)
    rep_E = rng.uniform(80.0, 250.0, size=R).astype(np.float32)
    rep_T = np.geomspace(0.2, 6.0, R).astype(np.float32)
    cand_valid = (rng.random(B) > 0.25).astype(np.float32)
    # Avoid boundary u_rand ~= prob within 1e-6 float rounding so boolean accept masks match identically
    u_rand = np.clip(rng.uniform(0.02, 0.98, size=(R, B)).astype(np.float32), 0.02, 0.98)

    w_np = run_score_and_select_batch(cand_features, cfg, rep_E, rep_T, cand_valid, u_rand, via="numpy")
    w_cpu = run_score_and_select_batch(cand_features, cfg, rep_E, rep_T, cand_valid, u_rand, via="cpu")
    w_shd_cpu = run_score_and_select_batch(cand_features, cfg, rep_E, rep_T, cand_valid, u_rand, via="shard(cpu, k=2)")

    assert w_cpu.provenance[0].target == "cpu"
    for a, b, c in zip(w_np.value[:3], w_cpu.value[:3], w_shd_cpu.value[:3]):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(b, c, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(w_np.value[3], w_cpu.value[3])
    np.testing.assert_array_equal(w_cpu.value[4], w_shd_cpu.value[4])

    # Spot-check against scalar Python math.exp(-dE / T)
    for r in (0, 7, 15):
        for b in (0, 13, 511, 1023):
            py_E = (
                float(cand_features[b, 0]) * cfg.w_tokens
                + float(cand_features[b, 1])
                + float(cand_features[b, 2]) * cfg.w_nesting
                + float(cand_features[b, 3]) * cfg.w_decl
            )
            assert float(w_cpu.value[0][b]) == pytest.approx(py_E, rel=1e-5)
            dE = py_E - float(rep_E[r])
            expected_p = 0.0 if cand_valid[b] < 0.5 else (1.0 if dE <= 0 else math.exp(max(-80.0, -dE / float(rep_T[r]))))
            assert float(w_cpu.value[2][r, b]) == pytest.approx(expected_p, rel=1e-5, abs=1e-6)

    if _metal_available():
        w_mtl = run_score_and_select_batch(cand_features, cfg, rep_E, rep_T, cand_valid, u_rand, via="metal")
        w_shd_het = run_score_and_select_batch(cand_features, cfg, rep_E, rep_T, cand_valid, u_rand, via="shard(metal, cpu)")
        assert w_mtl.provenance[0].target == "metal"
        for a, m, h in zip(w_cpu.value[:3], w_mtl.value[:3], w_shd_het.value[:3]):
            np.testing.assert_allclose(a, m, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(a, h, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(w_cpu.value[3], w_mtl.value[3])
        np.testing.assert_array_equal(w_cpu.value[4], w_mtl.value[4])
        np.testing.assert_array_equal(w_cpu.value[4], w_shd_het.value[4])


@pytest.mark.skipif(not HAS_OCOMPUTE, reason="ocompute not available")
def test_prefilter_bit_exact_64bit_fv_mask_and_no_xor_multiplicity_collision():
    rng = np.random.default_rng(99)
    B = 512
    meta = np.zeros((B, 8), dtype=np.uint32)
    bags = rng.integers(0, 0xFFFFFFFF, size=(B, 4), dtype=np.uint32)
    ca1 = np.full((B, MAX_AC_CHILDREN), PAD_CHILD_P1, dtype=np.uint32)
    cb1 = np.full((B, MAX_AC_CHILDREN), PAD_CHILD_P1, dtype=np.uint32)
    ca2 = np.full((B, MAX_AC_CHILDREN), PAD_CHILD_P2, dtype=np.uint32)
    cb2 = np.full((B, MAX_AC_CHILDREN), PAD_CHILD_P2, dtype=np.uint32)

    # Row 0: high-bit (bit 61) free variable inside scope -> LEGAL (escaped == 0)
    meta[0] = (0, 1 << 29, 0, (1 << 29) | (1 << 3), 0, 0, 0, 0)
    # Row 1: high-bit (bit 62) free variable outside scope with max_params=0 -> ILLEGAL (escaped == 1)
    meta[1] = (0, 1 << 30, 0, 1 << 29, 0, 0, 0, 0)
    # Row 2: sticky >64-binder fv_overflow bit set -> SAFE BYPASS (LEGAL despite escaped bits!)
    meta[2] = (0xFFFFFFFF, 0xFFFFFFFF, 0, 0, 0, 0, 0, FLAG_FV_OVERFLOW)
    # Row 3: `a + a` vs `b + b` multiplicity test (would collide under XOR `x ^ x = 0`, MUST NOT match over GF(p)!)
    meta[3] = (0, 0, 0, 0, 0, 0, 4, FLAG_REQUIRE_AC)
    ca1[3, :2], ca2[3, :2] = 7777, 7777
    cb1[3, :2], cb2[3, :2] = 9999, 9999
    # Row 4: commuted 5-term AC multiset `[11, 22, 33, 44, 22]` vs `[22, 44, 11, 22, 33]` -> EXACT MATCH!
    meta[4] = (0, 0, 0, 0, 0, 0, 4, FLAG_REQUIRE_AC)
    ca1[4, :5] = [11, 22, 33, 44, 22]
    ca2[4, :5] = [11, 22, 33, 44, 22]
    cb1[4, :5] = [22, 44, 11, 22, 33]
    cb2[4, :5] = [22, 44, 11, 22, 33]

    for i in range(5, B):
        fv64 = int(rng.integers(0, 1 << 62))
        sc64 = int(rng.integers(0, 1 << 62))
        meta[i] = (
            fv64 & 0xFFFFFFFF, (fv64 >> 32) & 0xFFFFFFFF,
            sc64 & 0xFFFFFFFF, (sc64 >> 32) & 0xFFFFFFFF,
            0, 0, int(rng.integers(0, 16)),
            FLAG_FROZEN if (i % 19 == 0) else 0,
        )
        row = rng.integers(1, 500000, size=6, dtype=np.uint32)
        ca1[i, :6], ca2[i, :6] = row, row
        perm = rng.permutation(6)
        cb1[i, :6], cb2[i, :6] = row[perm], row[perm]

    batch = CandidateBatchSoA(
        moves=[Move("automate_decl", "x")] * B,
        candidates=[None] * B,
        touched_sets=[set()] * B,
        replica_owners=np.full(B, -1, dtype=np.int32),
        cand_features=np.zeros((B, 4), dtype=np.float32),
        meta_u32=meta,
        bag_sigs_u32=bags,
        ac_children_a_p1=ca1,
        ac_children_b_p1=cb1,
        ac_children_a_p2=ca2,
        ac_children_b_p2=cb2,
    )

    r_np = run_prefilter_candidates(batch, via="numpy").value
    r_cpu = run_prefilter_candidates(batch, via="cpu").value
    r_shd = run_prefilter_candidates(batch, via="shard(cpu, k=2)").value

    for idx in range(len(r_np)):
        np.testing.assert_array_equal(r_np[idx], r_cpu[idx])
        np.testing.assert_array_equal(r_cpu[idx], r_shd[idx])

    legal = r_cpu[0]
    esc = r_cpu[1]
    ac_match = r_cpu[4]
    assert int(legal[0]) == 1 and int(esc[0]) == 0
    assert int(legal[1]) == 0 and int(esc[1]) == 1
    assert int(legal[2]) == 1 and int(esc[2]) == 64  # fv_overflow safe bypass!
    assert int(ac_match[3]) == 0 and int(legal[3]) == 0  # `a + a` != `b + b`!
    assert int(ac_match[4]) == 1 and int(legal[4]) == 1  # commuted multiset matches!

    if _metal_available():
        r_mtl = run_prefilter_candidates(batch, via="metal").value
        for idx in range(len(r_cpu)):
            np.testing.assert_array_equal(r_cpu[idx], r_mtl[idx])


def test_gpgpu_have_groups_matches_normal_py_across_all_stress_cases():
    cases = [
        (SUMSQ, "sum_sq_ge"),
        ((STRESS / "L1_commuted.lean").read_text(), "L1"),
        ((STRESS / "L2_mixed_proofs.lean").read_text(), "L2"),
        ((STRESS / "L3_intro_vars.lean").read_text(), "L3"),
        ((STRESS / "L5_compound_terms.lean").read_text(), "L5"),
        (SUMSQ.replace("have h3 : 2 * (c * a) ≤ c ^ 2 + a ^ 2", "have h3 : 2 * (c * a) ≤ c ^ 2 + a ^ 3"), "sum_sq_ge"),
    ]
    targets = ["numpy"]
    if HAS_OCOMPUTE:
        targets.append("cpu")
    if _metal_available():
        targets.append("metal")

    for src, tname in cases:
        d = LeanFile.parse(src).get(tname)
        expected = sorted(sorted(g) for g in have_groups(d).values())
        for via in targets:
            got = sorted(sorted(g) for g in gpgpu_have_groups(d, via=via))
            assert got == expected, f"mismatch on {tname} via={via}: got {got}, expected {expected}"


def test_zero_false_negatives_on_rev_scrambled_and_sumsq_prunes_doomed_extracts():
    cfg = Config()
    # 1) On SumSq, `h1, h2, h3` reference outer theorem variables `a, b, c` without local have binders:
    #    `extract_have` on them is doomed in Lean 4 and MUST be pruned by GPU fv_mask!
    f_sq = LeanFile.parse(SUMSQ)
    soa_sq = pack_proof_soa(f_sq, cfg)
    moves_sq = enumerate_moves(f_sq, cfg.tactics + ["linarith"], set(), "sum_sq_ge")
    batch_sq = pack_candidate_batch_soa(f_sq, soa_sq, f_sq, "sum_sq_ge", moves_sq, cfg)
    via = "metal" if _metal_available() else ("cpu" if HAS_OCOMPUTE else "numpy")
    legal_sq = run_prefilter_candidates(batch_sq, via=via).value[0]
    extract_verdicts = [int(legal_sq[i]) for i, m in enumerate(moves_sq) if m.kind == "extract_have"]
    generalize_verdicts = [int(legal_sq[i]) for i, m in enumerate(moves_sq) if m.kind == "generalize" and not m.args.get("hyps")]
    assert extract_verdicts == [0] * len(extract_verdicts)  # all 6 doomed extracts pruned in <1 ms!
    assert all(v == 1 for v in generalize_verdicts)

    # 2) On Rev_scrambled, EVERY move accepted by `oracle` must have `legal == 1` (Zero False Negatives!),
    #    while `extract_have(rev_rev, rev_app)` (which depends on unextracted earlier haves) is pruned!
    f_rev = LeanFile.parse(REV)
    scr = scramble(f_rev, "rev_rev", MockChecker(oracle), verbose=lambda *_: None)
    soa_scr = pack_proof_soa(scr, cfg)
    moves_scr = enumerate_moves(scr, cfg.tactics, set(), "rev_rev")
    batch_scr = pack_candidate_batch_soa(scr, soa_scr, scr, "rev_rev", moves_scr, cfg)
    legal_scr = run_prefilter_candidates(batch_scr, via=via).value[0]
    for i, (mv, cand) in enumerate(zip(moves_scr, batch_scr.candidates)):
        if cand is not None and oracle(cand.render()):
            assert int(legal_scr[i]) == 1, f"false negative on valid move {mv.describe()}"


# ---------------------------------------------------------------------------
# 4. LAN Guardrails, Ephemeral `:8790`-Protocol `oBorg` Test, & `Witness` Soundness

def test_lan_only_guardrails_block_public_and_tailscale():
    assert validate_lan_host("10.0.0.133") == "10.0.0.133"
    assert validate_lan_host("127.0.0.1") == "127.0.0.1"
    assert validate_lan_host("Jamess-Mac-Studio.local") == "Jamess-Mac-Studio.local"
    assert validate_lan_url("http://127.0.0.1:8790/") == "http://127.0.0.1:8790"

    for forbidden_host in ("8.8.8.8", "example.com", "100.100.100.100", "fd7a:115c:a1e0::1"):
        with pytest.raises(OffLanDispatchError):
            validate_lan_host(forbidden_host)
    with pytest.raises(OffLanDispatchError):
        LanLeanNode(name="cloud", host="34.120.1.1")
    with pytest.raises(OffLanDispatchError):
        OBorgCollectiveClient("https://api.openai.com")


def test_oborg_collective_client_ephemeral_protocol_and_fallback():
    state = {"workers": {"ps5-1": {"gpu": "PS5 RDNA2", "threads": 8}}, "throttle": 0.45}

    class _MockOBorgHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path == "/api/status":
                body = json.dumps({"lan_only": True, "workers": state["workers"], "throttle": state["throttle"]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self):
            if self.path == "/api/dispatch":
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode())
                p = int(payload["params"]["p"])
                sc = int(payload["params"]["scale"])
                bi = int(payload["params"]["bias"])
                out = [(int(x) * sc + bi) % p for x in payload["data"]]
                body = json.dumps({"ok": True, "out": out, "tier": "ps5-webgl2", "kernel_ms": 0.42, "worker_id": "ps5-1"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    # Bind strictly to OS-assigned ephemeral port 0 so live running ports 8788-8793 are NEVER touched!
    srv = socketserver.TCPServer(("127.0.0.1", 0), _MockOBorgHandler)
    port = srv.server_address[1]
    assert port not in (8788, 8789, 8790, 8793)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = OBorgCollectiveClient(f"http://127.0.0.1:{port}", timeout_s=2.0)
        out, meta = client.dispatch_gf_prefilter([10, 20, 30], p=65521, scale=313, bias=97)
        assert meta["backend"] == "oborg-8790" and meta["worker_id"] == "ps5-1"
        np.testing.assert_array_equal(out, np.array([(10 * 313 + 97) % 65521, (20 * 313 + 97) % 65521, (30 * 313 + 97) % 65521], dtype=np.uint32))

        # When 0 workers are active, client falls back locally without error
        state["workers"] = {}
        out2, meta2 = client.dispatch_gf_prefilter([10, 20, 30], p=65521, scale=313, bias=97)
        assert meta2["backend"] == "local-fallback"
        np.testing.assert_array_equal(out, out2)
    finally:
        srv.shutdown()
        srv.server_close()


def test_witness_monad_soundness_rejects_sorry_tampered_sig_and_bad_proof():
    cfg = Config()
    orig = LeanFile.parse(REV)
    checker = MockChecker(oracle)

    w_good = wrap_verified_proof_witness(orig, orig.clone(), "rev_rev", checker, cfg)
    assert w_good.trust == "AGREE"
    assert w_good.trust_evidence.verified is True
    assert w_good.trust_evidence.zero_sorry is True
    assert w_good.trust_evidence.target_signature_identical is True
    assert w_good.trust_evidence.kernel_exit_zero is True

    bad_sorry = orig.clone()
    bad_sorry.get("app_nil").set_body(" sorry")
    w_sorry = wrap_verified_proof_witness(orig, bad_sorry, "rev_rev", checker, cfg)
    assert w_sorry.trust == "DISAGREE"
    assert w_sorry.trust_evidence.verified is False
    assert w_sorry.trust_evidence.zero_sorry is False

    bad_sig = orig.clone()
    bad_sig.get("rev_rev").signature = " (xs : List Nat) : xs = xs "
    w_sig = wrap_verified_proof_witness(orig, bad_sig, "rev_rev", checker, cfg)
    assert w_sig.trust == "DISAGREE"
    assert w_sig.trust_evidence.target_signature_identical is False

    bad_kernel = orig.clone()
    bad_kernel.get("app_nil").set_body(" by simp")
    w_kern = wrap_verified_proof_witness(orig, bad_kernel, "rev_rev", checker, cfg)
    assert w_kern.trust == "DISAGREE"
    assert w_kern.trust_evidence.kernel_exit_zero is False


# ---------------------------------------------------------------------------
# 5. Real `~/.elan/bin/lean` End-to-End GPGPU Parallel-Tempering + Cluster Checker Test

@pytest.mark.skipif(not Path(LEAN_BIN).exists(), reason="Real Lean 4 binary (~/.elan/bin/lean) not installed")
def test_end_to_end_real_lean4_gpgpu_parallel_tempering_anneal():
    orig = LeanFile.parse(REV)
    cfg = Config(steps=240, seed=0, polish_budget=80)
    checker = ClusterKernelChecker(None, workers=4, timeout=60.0, lean_cmd=[LEAN_BIN])
    try:
        # 1) Scramble Rev.lean under real Lean 4 kernel check
        scrambled = scramble(orig, "rev_rev", checker, verbose=lambda *_: None)
        assert scrambled.names() == ["rev_rev"]
        e_scrambled = energy(scrambled, cfg).total

        # 2) Anneal on Apple M3 Ultra Metal GPGPU (or CPU C-JIT if Metal unavailable) + 4 real Lean 4 workers
        via = "metal" if _metal_available() else ("cpu" if HAS_OCOMPUTE else "numpy")
        witness = anneal_gpgpu_cluster(
            scrambled,
            "rev_rev",
            checker,
            Config(steps=160, seed=0, polish_budget=40),
            via=via,
            num_replicas=4,
            top_k_check=3,
            max_epochs=14,
        )
        reduced = witness.value
        te = witness.trust_evidence

        assert witness.trust == "AGREE"
        assert te.verified is True
        assert te.status == "VERIFIED"
        assert te.zero_sorry is True
        assert te.target_signature_identical is True
        assert te.kernel_exit_zero is True
        assert te.gpu_candidates_scored > 0
        assert te.gpu_prefilter_pruned > 0
        assert te.final_energy < e_scrambled
        assert check_invariants(orig, reduced, "rev_rev", cfg) is None

        # Verify key conceptual lemmas were recovered and verified by real Lean 4!
        recovered_stmts = {d.statement_key() for d in reduced.decls()}
        for idea in ("app_nil", "app_assoc", "rev_app", "rev_rev"):
            assert orig.get(idea).statement_key() in recovered_stmts, reduced.names()
    finally:
        checker.close()
