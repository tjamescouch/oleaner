"""Cluster Multi-Node `KernelChecker`, `:8790` `oBorg` Collective Adapter, and `Witness` Parallel-Tempering Annealer.

Implements `owl/components/ocompute-dispatch.md` and `owl/behaviors/parallel-tempering-dispatch.md`:
  1. `ClusterKernelChecker`:
     Thread-safe content-addressed `(sha256 -> CheckResult)` memoization cache fronting
     concurrent local Lean 4 (`~/.elan/bin/lean` / `lake env lean` / `ReplChecker`) workers
     plus optional strictly-LAN SSH Mac worker nodes (`OMP_NUM_THREADS=4` capped).
  2. `OBorgCollectiveClient`:
     Strictly opt-in, LAN/loopback-guarded adapter for the `:8790` `oBorg` browser
     collective (`GET /api/status`, `POST /api/dispatch` `gf_p_mac` / `poly_horner_reduce`
     pre-filter micro-shards), degrading gracefully to local `@oc.omnijit` when no
     browser peers are active.
  3. `TrustEvidence` & `wrap_verified_proof_witness`:
     Monadic `ocompute.Witness[LeanFile]` packaging with formal `TrustEvidence`:
     promotes to `trust == "AGREE"` (`VERIFIED`) iff the final minimal proof passes
     `check_invariants` (byte-identical ws-normalized target theorem signature, unchanged
     non-theorem chunks, zero `sorry`/forbidden tokens) AND real trusted Lean 4 kernel
     verification (`exit_code == 0`, zero errors, zero `sorry`).
  4. `GPGPUAnnealer` & `anneal_gpgpu_cluster`:
     Multi-replica Parallel-Tempering (`T_1 < T_2 < ... < T_R`) + `@oc.omnijit` GPU
     `fv_mask` / AC pre-filtering + `@oc.omnijit` GPU `Delta-E` & Metropolis selection +
     top-k parallel `ClusterKernelChecker.check_batch` + `@oc.omnijit` replica exchange +
     GPU-prescreened zero-temperature polish.

Only the single-machine path has been run. The LAN SSH worker path has no test that
executes it, and no multi-machine run is recorded.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import math
import ipaddress
import json
import os
import random
import re
import shlex
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .anneal import Stats, check_invariants
from .checker import Checker, CheckResult, FileChecker, parse_lean_output
from .config import Config
from .energy import energy
from .gpgpu import (
     FallbackEvidence,
    FallbackRecord,
    FallbackWitness,
    HAS_OCOMPUTE,
    ProofSoA,
    gpgpu_replica_exchange_swaps,
    numpy_replica_exchange_swaps,
    oc,
    pack_candidate_batch_soa,
    pack_proof_soa,
    run_prefilter_candidates,
    run_score_and_select_batch,
)
from .moves import Move, enumerate_moves
from .proof import Decl, LeanFile
from .syntax import code_text, ident_re

# ---------------------------------------------------------------------------
# Strict LAN-Only Network Guardrails (Command Center & ocompute invariant)

_LAN_NETS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("fc00::/7"),
)
_BLOCKED_OVERLAY_NETS = (
    ipaddress.ip_network("100.64.0.0/10"),          # Tailscale / CGNAT
    ipaddress.ip_network("fd7a:115c:a1e0::/48"),    # Tailscale IPv6 ULA
)
_MDNS_LOCAL_RE = re.compile(r"^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.local\.?$")
_SSH_USER_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9._-]{0,31}$")

POLITE_THREAD_ENV = {
    "OMP_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
    "VECLIB_MAXIMUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
}


class OffLanDispatchError(ValueError):
    """Raised when an off-LAN, public, or VPN-overlay endpoint is passed to cluster dispatch."""


def validate_lan_host(host: str) -> str:
    """Ensure `host` is strictly loopback, RFC1918/link-local/ULA LAN IP, or single-label `.local`."""
    cleaned = (host or "").strip()
    if not cleaned:
        raise OffLanDispatchError("Empty host is not allowed")
    if cleaned.lower() == "localhost":
        return cleaned
    bare = cleaned.split("%", 1)[0].strip("[]")
    if _MDNS_LOCAL_RE.fullmatch(bare):
        return cleaned
    try:
        addr = ipaddress.ip_address(bare)
    except ValueError as exc:
        raise OffLanDispatchError(
            f"Refusing non-LAN host {host!r}: only private LAN IPs, loopback, or single-label .local mDNS allowed"
        ) from exc
    if any(addr in bad for bad in _BLOCKED_OVERLAY_NETS):
        raise OffLanDispatchError(f"Refusing VPN/CGNAT overlay address {host!r} (strict LAN-only boundary)")
    if not any(addr in net for net in _LAN_NETS):
        raise OffLanDispatchError(f"Refusing public/non-LAN IP address {host!r} (strict LAN-only boundary)")
    return cleaned


def validate_lan_url(url: str) -> str:
    """Validate an HTTP(S) URL points strictly to a LAN or loopback endpoint."""
    parsed = urllib.parse.urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https"):
        raise OffLanDispatchError(f"Unsupported URL scheme in {url!r}; expected http or https")
    if parsed.username or parsed.password:
        raise OffLanDispatchError("Credentials in URLs are forbidden")
    if not parsed.hostname:
        raise OffLanDispatchError(f"Missing hostname in {url!r}")
    validate_lan_host(parsed.hostname)
    return url.strip().rstrip("/")


# ---------------------------------------------------------------------------
# Polite Local & LAN SSH Lean 4 Workers + Multi-Worker `ClusterKernelChecker`

@dataclass(frozen=True)
class LanLeanNode:
    """Strictly-LAN SSH worker descriptor for remote Lean 4 kernel checking."""

    name: str
    host: str
    user: str | None = None
    port: int = 22
    identity_file: str | None = None
    known_hosts_file: str | None = None
    lean_bin: str = "~/.elan/bin/lean"
    timeout: float = 60.0

    def __post_init__(self) -> None:
        validate_lan_host(self.host)
        if self.user is not None and not _SSH_USER_RE.fullmatch(self.user):
            raise ValueError(f"Invalid SSH username {self.user!r}")
        if not (1 <= int(self.port) <= 65535):
            raise ValueError(f"Invalid SSH port {self.port!r}")


class PoliteFileChecker(FileChecker):
    """`FileChecker` enforcing polite BLAS/OpenMP thread caps on every Lean subprocess."""

    def _check(self, src: str) -> CheckResult:
        h = f"{hashlib.sha256(src.encode()).hexdigest()[:16]}_{threading.get_ident() & 0xFFFF:04x}"
        path = self.workdir / f"Check_{h}.lean"
        path.write_text(src)
        env = {**os.environ, **POLITE_THREAD_ENV}
        try:
            p = subprocess.run(
                self.cmd + [str(path)],
                cwd=self.project or self.workdir,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env,
            )
            return parse_lean_output(p.stdout + p.stderr, p.returncode)
        except subprocess.TimeoutExpired:
            return CheckResult(False, [f"timeout after {self.timeout}s"])
        except FileNotFoundError:
            return CheckResult(False, [f"Lean binary not found: {self.cmd[0]}"])
        except OSError as exc:
            return CheckResult(False, [f"failed to run Lean: {exc}"])
        finally:
            path.unlink(missing_ok=True)


class LanSshChecker(Checker):
    """Key-only hardened LAN SSH Lean 4 checker (`-F /dev/null`, no ProxyJump, no passwords)."""

    def __init__(self, node: LanLeanNode):
        super().__init__(None)
        self.node = node

    def _check(self, src: str) -> CheckResult:
        target = f"{self.node.user}@{self.node.host}" if self.node.user else self.node.host
        ssh_cmd = [
            "ssh",
            "-F", "/dev/null",
            "-T",
            "-e", "none",
            "-p", str(self.node.port),
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=5",
            "-o", "ControlMaster=no",
            "-o", "ControlPath=none",
            "-o", "IdentitiesOnly=yes",
            "-o", "PubkeyAuthentication=yes",
            "-o", "PasswordAuthentication=no",
            "-o", "KbdInteractiveAuthentication=no",
            "-o", "GSSAPIAuthentication=no",
            "-o", "ProxyCommand=none",
            "-o", "ProxyJump=none",
            "-o", "ClearAllForwardings=yes",
            "-o", "ForwardAgent=no",
            "-o", "ForwardX11=no",
        ]
        if self.node.known_hosts_file:
            ssh_cmd += [
                "-o", "StrictHostKeyChecking=yes",
                "-o", "GlobalKnownHostsFile=/dev/null",
                "-o", f"UserKnownHostsFile={self.node.known_hosts_file}",
            ]
        else:
            ssh_cmd += ["-o", "StrictHostKeyChecking=yes"]
        if self.node.identity_file:
            ssh_cmd += ["-i", self.node.identity_file]

        h = hashlib.sha256(src.encode()).hexdigest()[:16]
        remote_script = (
            "set -e\n"
            "TMPF=$(mktemp \"${TMPDIR:-/tmp}/oleaner_" + h + "_XXXXXX.lean\")\n"
            "trap 'rm -f \"$TMPF\"' EXIT\n"
            "cat > \"$TMPF\"\n"
            "OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 "
            f"{self.node.lean_bin} \"$TMPF\"\n"
        )
        try:
            p = subprocess.run(
                ssh_cmd + [target, "/bin/sh", "-c", shlex.quote(remote_script)],
                input=src,
                capture_output=True,
                text=True,
                timeout=self.node.timeout,
            )
            return parse_lean_output(p.stdout + p.stderr, p.returncode)
        except subprocess.TimeoutExpired:
            return CheckResult(False, [f"LAN node {self.node.name} timeout after {self.node.timeout}s"])


class ClusterKernelChecker(Checker):
    """Thread-safe parallel Lean 4 `KernelChecker` pool with content-addressed SHA-256 memoization."""

    def __init__(
        self,
        project: Path | None = None,
        *,
        workers: int = 4,
        timeout: float = 120.0,
        cache_path: Path | None = None,
        lean_cmd: list[str] | None = None,
        worker_checkers: Sequence[Checker] | None = None,
        lan_nodes: Sequence[LanLeanNode] = (),
    ):
        super().__init__(cache_path)
        self._lock = threading.RLock()
        self.batch_dedup_hits = 0
        self.worker_Slot_calls: dict[str, int] = {}

        if worker_checkers is not None:
            self._workers = list(worker_checkers)
            self._worker_labels = [f"worker-{i}" for i in range(len(self._workers))]
        else:
            n_local = max(1, int(workers))
            self._workers = []
            self._worker_labels = []
            for i in range(n_local):
                fc = PoliteFileChecker(project, timeout=timeout, cache_path=None)
                if lean_cmd is not None:
                    fc.cmd = list(lean_cmd)
                self._workers.append(fc)
                self._worker_labels.append(f"local-lean-{i}")
            for ln in lan_nodes:
                self._workers.append(LanSshChecker(ln))
                self._worker_labels.append(f"lan-{ln.name}")

        self._max_workers = max(1, len(self._workers))
        self._pool = cf.ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="oleaner-lean")
        self._rr = 0
        salts = [getattr(w, "cache_salt", w.__class__.__name__) for w in self._workers]
        self.cache_salt = "cluster|" + "|".join(salts)

    def _next_worker(self) -> tuple[str, Checker]:
        with self._lock:
            idx = self._rr % len(self._workers)
            self._rr += 1
            return self._worker_labels[idx], self._workers[idx]

    def _check(self, src: str) -> CheckResult:
        label, w = self._next_worker()
        res = w._check(src)
        with self._lock:
            self.worker_Slot_calls[label] = self.worker_Slot_calls.get(label, 0) + 1
        return res

    def check(self, src: str) -> CheckResult:
        key = self.cache_key(src)
        with self._lock:
            hit = self.cache.get(key)
            if hit is not None:
                self.hits += 1
                return hit
        t0 = time.time()
        r = self._check(src)
        r.seconds = time.time() - t0
        with self._lock:
            self.calls += 1
            self.seconds += r.seconds
            self.cache.put(key, r)
            if self.calls % 20 == 0:
                self.cache.save()
        return r

    def check_batch(self, sources: Sequence[str]) -> list[CheckResult]:
        """Deduplicate `sources` by SHA-256, serve cache hits immediately, and elaborate misses in parallel."""
        if not sources:
            return []
        results: list[CheckResult | None] = [None] * len(sources)
        pending_by_key: dict[str, tuple[str, list[int]]] = {}

        with self._lock:
            for idx, src in enumerate(sources):
                key = self.cache_key(src)
                hit = self.cache.get(key)
                if hit is not None:
                    self.hits += 1
                    results[idx] = hit
                elif key in pending_by_key:
                    self.batch_dedup_hits += 1
                    pending_by_key[key][1].append(idx)
                else:
                    pending_by_key[key] = (src, [idx])

        if pending_by_key:
            keys = list(pending_by_key.keys())

            def _eval_one(k: str) -> tuple[str, CheckResult]:
                src_text = pending_by_key[k][0]
                t0 = time.time()
                r = self._check(src_text)
                r.seconds = time.time() - t0
                return k, r

            futs = [self._pool.submit(_eval_one, k) for k in keys]
            for fut in futs:
                k, res = fut.result()
                with self._lock:
                    self.calls += 1
                    self.seconds += res.seconds
                    self.cache.put(k, res)
                for pos in pending_by_key[k][1]:
                    results[pos] = res
            with self._lock:
                if self.calls % 20 == 0:
                    self.cache.save()

        return [r if r is not None else CheckResult(False, ["internal batch error"]) for r in results]

    def close(self) -> None:
        with self._lock:
            super().close()
        self._pool.shutdown(wait=True)
        for w in self._workers:
            try:
                w.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# `:8790` `oBorg` Browser Collective Pre-Filter Adapter (Strictly Opt-In, LAN-Only)

class OBorgCollectiveClient:
    """Opt-in client for the `:8790` `oBorg` (`PS5CoordinatorServer`) LAN WebGL2/WebGPU collective.

    Never touches any network port unless explicitly instantiated and called with an
    opt-in `endpoint`. All collective outputs are treated strictly as UNTRUSTED pre-filter
    hints that never bypass `KernelChecker`.
    """

    def __init__(self, endpoint: str = "http://127.0.0.1:8790", timeout_s: float = 2.0):
        self.endpoint = validate_lan_url(endpoint)
        self.timeout_s = float(timeout_s)
        self.dispatches = 0
        self.fallbacks = 0

    def probe_status(self) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.endpoint}/api/status", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                workers = data.get("workers") or {}
                throttle = float(data.get("throttle", 0.0))
                return {
                    "online": True,
                    "active_workers": len(workers),
                    "throttle": throttle,
                    "ready": len(workers) > 0 and throttle > 0.0,
                    "raw": data,
                }
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            return {"online": False, "active_workers": 0, "throttle": 0.0, "ready": False, "error": str(exc)}

    def dispatch_gf_prefilter(
        self,
        values: Sequence[int] | np.ndarray,
        *,
        p: int = 65521,
        scale: int = 313,
        bias: int = 97,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Dispatch a `gf_p_mac` fingerprint shard to `:8790` when browser workers are ready; else local NumPy."""
        arr = np.asarray(values, dtype=np.int64).reshape(-1)
        status = self.probe_status()
        if status.get("ready"):
            payload = json.dumps({
                "name": "oleaner_ac_prefilter",
                "op": "gf_p_mac",
                "domain": "gf_p",
                "params": {"p": int(p), "scale": int(scale), "bias": int(bias)},
                "strict_precision": True,
                "data": [int(x) % int(p) for x in arr.tolist()],
                "timeout_s": self.timeout_s,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{self.endpoint}/api/dispatch",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s + 0.5) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                    if res.get("ok") and isinstance(res.get("out"), list) and len(res["out"]) == arr.size:
                        self.dispatches += 1
                        return np.asarray(res["out"], dtype=np.uint32), {
                            "backend": "oborg-8790",
                            "tier": res.get("tier", "oborg-webgl2"),
                            "worker_id": res.get("worker_id", ""),
                            "kernel_ms": res.get("kernel_ms", 0.0),
                        }
            except (urllib.error.URLError, TimeoutError, OSError, ValueError):
                pass

        self.fallbacks += 1
        local = ((arr * int(scale) + int(bias)) % int(p)).astype(np.uint32)
        return local, {"backend": "local-fallback", "reason": "no_active_oborg_workers"}


# ---------------------------------------------------------------------------
# Formal `TrustEvidence` & `ocompute.Witness[LeanFile]` Verification Monad

@dataclass(frozen=True)
class TrustEvidence:
    """Formal soundness certificate for an annealed `LeanFile`."""

    verified: bool
    status: str                       # "VERIFIED" | "REJECTED"
    zero_sorry: bool
    target_signature_identical: bool
    non_theorem_chunks_identical: bool
    kernel_exit_zero: bool
    target: str
    initial_energy: float
    final_energy: float
    gpu_backend: str
    gpu_candidates_scored: int
    gpu_prefilter_pruned: int
    kernel_checks: int
    cache_hits: int
    replica_swaps: int
    wall_seconds: float
    errors: tuple[str, ...] = ()


_SORRY_IDENT_RE = ident_re("sorry")


def wrap_verified_proof_witness(
    orig: LeanFile,
    candidate: LeanFile,
    target: str,
    trusted_checker: Checker,
    cfg: Config,
    *,
    prior_records: Sequence[Any] = (),
    gpu_backend: str = "auto",
    gpu_candidates_scored: int = 0,
    gpu_prefilter_pruned: int = 0,
    replica_swaps: int = 0,
    wall_seconds: float = 0.0,
    force_fresh_kernel_check: bool = True,
):
    """Re-verify `candidate` with the trusted Lean 4 kernel and wrap in `ocompute.Witness[LeanFile]`."""
    t0 = time.perf_counter()
    orig_t = orig.get(target)
    cand_t = candidate.get(target)
    sig_ok = orig_t is not None and cand_t is not None and orig_t.statement_key() == cand_t.statement_key()

    raw0 = [c for c in orig.chunks if not isinstance(c, Decl)]
    raw1 = [c for c in candidate.chunks if not isinstance(c, Decl)]
    chunks_ok = raw0 == raw1

    zero_sorry = True
    for d in candidate.decls():
        cleaned = code_text(d.prefix + d.signature + d.body)
        if _SORRY_IDENT_RE.search(cleaned):
            zero_sorry = False
            break

    inv_err = check_invariants(orig, candidate, target, cfg)
    rendered = candidate.render()

    if inv_err is None and zero_sorry and sig_ok and chunks_ok:
        if force_fresh_kernel_check:
            kres = trusted_checker._check(rendered)
            trusted_checker.calls += 1
        else:
            kres = trusted_checker.check(rendered)
        kernel_ok = bool(kres.ok)
        errs = tuple(kres.errors)
    else:
        kernel_ok = False
        errs = tuple([inv_err] if inv_err else ["failed sorry/signature/chunk soundness gate"])

    check_dt = time.perf_counter() - t0
    verified = bool(sig_ok and chunks_ok and zero_sorry and inv_err is None and kernel_ok)
    e0 = energy(orig, cfg).total
    e1 = energy(candidate, cfg).total

    te = TrustEvidence(
        verified=verified,
        status="VERIFIED" if verified else "REJECTED",
        zero_sorry=zero_sorry,
        target_signature_identical=sig_ok,
        non_theorem_chunks_identical=chunks_ok,
        kernel_exit_zero=kernel_ok,
        target=target,
        initial_energy=e0,
        final_energy=e1,
        gpu_backend=gpu_backend,
        gpu_candidates_scored=gpu_candidates_scored,
        gpu_prefilter_pruned=gpu_prefilter_pruned,
        kernel_checks=trusted_checker.calls,
        cache_hits=trusted_checker.hits,
        replica_swaps=replica_swaps,
        wall_seconds=wall_seconds,
        errors=errs,
    )

    proof_hash = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
    detail = {
        "trust_status": te.status,
        "zero_sorry": te.zero_sorry,
        "target_signature_identical": te.target_signature_identical,
        "non_theorem_chunks_identical": te.non_theorem_chunks_identical,
        "lean_exit_code": 0 if te.kernel_exit_zero else 1,
        "E_start": round(e0, 2),
        "E_final": round(e1, 2),
        "gpu_candidates_scored": gpu_candidates_scored,
        "gpu_prefilter_pruned": gpu_prefilter_pruned,
        "kernel_checks": trusted_checker.calls,
        "cache_hits": trusted_checker.hits,
        "replica_swaps": replica_swaps,
    }
    if errs:
        detail["error"] = errs[0][:300]

    if HAS_OCOMPUTE:
        parent_ids = oc.witness.tips(prior_records) if prior_records else ()
        k_rec = oc.Record.new(
            parents=parent_ids,
            stage=proof_hash,
            target="lean4-kernel",
            label="lean4-kernel-verify",
            device=trusted_checker.__class__.__name__,
            precision="dependent-cic-exact",
            wall_s=check_dt,
            kernel_s=check_dt,
            cached=False,
            counters={
                "gpu_scored": gpu_candidates_scored,
                "gpu_pruned": gpu_prefilter_pruned,
                "kernel_calls": trusted_checker.calls,
                "cache_hits": trusted_checker.hits,
            },
        )
        all_recs = tuple(prior_records) + (k_rec,)
        ev = oc.Evidence(
            kind="lean4-kernel",
            status="AGREE" if verified else "DISAGREE",
            detail=detail,
            covers=tuple(r.id for r in all_recs),
        )
        w = oc.Witness(candidate, all_recs, (ev,))
    else:
        k_rec = FallbackRecord(
            id="lean4-kernel-1",
            parents=tuple(r.id for r in prior_records),
            stage=proof_hash,
            target="lean4-kernel",
            label="lean4-kernel-verify",
            device=trusted_checker.__class__.__name__,
            precision="dependent-cic-exact",
            wall_s=check_dt,
            kernel_s=check_dt,
        )
        all_recs = tuple(prior_records) + (k_rec,)
        ev = FallbackEvidence(
            kind="lean4-kernel",
            status="AGREE" if verified else "DISAGREE",
            detail=detail,
            covers=tuple(r.id for r in all_recs),
        )
        w = FallbackWitness(candidate, all_recs, (ev,))

    # Attach structured TrustEvidence onto Witness footnote dictionary via object.__setattr__
    try:
        object.__setattr__(w, "trust_evidence", te)
    except Exception:
        pass
    return w


# ---------------------------------------------------------------------------
# Parallel-Tempering GPGPU + Cluster Annealer

@dataclass
class _ReplicaChain:
    idx: int
    temp: float
    state: LeanFile
    soa: ProofSoA
    energy: float
    frozen: set[str] = field(default_factory=set)
    tried: dict[str, dict[str, str]] = field(default_factory=dict)
    attempts: dict[str, int] = field(default_factory=dict)



def _move_priority_weight(mv: Move, base_file: LeanFile) -> float:
    # Expected P(accept) / T_lean ranking prior (oleaner_gpu_fpga_architecture.md §1.1).
    # Orders surviving candidates for top_k_check / polish without pruning any valid move.
    if mv.kind in ("generalize", "dedup", "delete_decl", "unalias"):
        return 0.95
    if mv.kind == "extract_have":
        return 0.88 if not mv.args.get("fresh") else 0.72
    if mv.kind == "inline_decl":
        return 0.65
    if mv.kind in ("automate_decl", "automate_have"):
        d = base_file.get(mv.target)
        body = (d.body if d is not None else "")
        has_induction = "induction " in body
        tac = mv.args.get("tactic", "")
        base_p = 0.04 if has_induction else 0.50
        if tac in ("rfl", "trivial"):
            return base_p * 1.1
        return base_p * 0.85
    return 0.20


class GPGPUAnnealer:
    """Parallel-Tempering speculative proof annealer cross-compiled via `@oc.omnijit`."""

    def __init__(
        self,
        start: LeanFile,
        target: str,
        checker: Checker,
        cfg: Config,
        *,
        via: str = "auto",
        num_replicas: int = 4,
        top_k_check: int = 4,
        swap_interval: int = 3,
        use_ocompute: bool = True,
        oborg_client: OBorgCollectiveClient | None = None,
        log_path: Path | None = None,
    ):
        if start.get(target) is None:
            raise ValueError(f"target theorem {target!r} not found")
        self.orig = start
        self.target = target
        self.checker = checker
        self.cfg = cfg
        self.via = via
        self.num_replicas = max(1, int(num_replicas))
        self.top_k_check = max(1, int(top_k_check))
        self.swap_interval = max(1, int(swap_interval))
        self.use_ocompute = use_ocompute
        self.oborg_client = oborg_client
        self.rng = np.random.default_rng(cfg.seed)
        self.py_rng = random.Random(cfg.seed)

        self.stats = Stats()
        self.gpu_candidates_scored = 0
        self.gpu_prefilter_pruned = 0
        self.replica_swaps = 0
        self.provenance_records: list[Any] = []
        self.history: list[dict[str, Any]] = []
        self.log_path = log_path
        self._log = open(log_path, "w") if log_path else None

        init_soa = pack_proof_soa(start, cfg)
        init_E = init_soa.energy_total(cfg)
        self.best = start
        self.best_E = init_E

        if self.num_replicas == 1:
            temps = [cfg.t_start]
        else:
            # Geometric temperature ladder T_0 < T_1 < ... < T_{R-1}
            ratio = (cfg.t_start / max(cfg.t_end, 1e-3)) ** (1.0 / (self.num_replicas - 1))
            temps = [cfg.t_end * (ratio ** r) for r in range(self.num_replicas)]

        self.replicas = [
            _ReplicaChain(
                idx=r,
                temp=float(temps[r]),
                state=start.clone(),
                soa=init_soa if r == 0 else pack_proof_soa(start, cfg),
                energy=init_E,
            )
            for r in range(self.num_replicas)
        ]

    def _record_witness(self, w: Any) -> None:
        if len(self.provenance_records) < 16 and getattr(w, "provenance", None):
            self.provenance_records.extend(w.provenance)

    def _emit(self, rec: dict[str, Any]) -> None:
        self.history.append(rec)
        if self._log:
            self._log.write(json.dumps(rec) + "\n")
            self._log.flush()

    def _peek_cache(self, src_text: str) -> CheckResult | None:
        key = self.checker.cache_key(src_text)
        if isinstance(self.checker, ClusterKernelChecker):
            with self.checker._lock:
                return self.checker.cache.get(key)
        return self.checker.cache.get(key)

    def _check_many(self, sources: list[str]) -> list[CheckResult]:
        if isinstance(self.checker, ClusterKernelChecker):
            return self.checker.check_batch(sources)
        return [self.checker.check(s) for s in sources]

    def _cooling_factor(self, epoch: int, max_epochs: int) -> float:
        if self.num_replicas > 1:
            # Parallel tempering holds ladder fixed while decaying slightly on final third
            return 1.0
        n = max(1, max_epochs - 1)
        return (self.cfg.t_end / max(self.cfg.t_start, 1e-6)) ** (epoch / n)

    def step_epoch(self, epoch: int, max_epochs: int) -> bool:
        """Execute one Parallel-Tempering GPGPU epoch across all `R` replicas."""
        any_progress_possible = False
        cool = self._cooling_factor(epoch, max_epochs)

        # Group replicas sharing identical current state digest so a single GPU batch
        # simultaneously evaluates all temperatures against the shared neighborhood!
        by_digest: dict[str, list[_ReplicaChain]] = {}
        for rep in self.replicas:
            by_digest.setdefault(hashlib.sha256(rep.state.render().encode()).hexdigest(), []).append(rep)

        pending_checks: list[tuple[_ReplicaChain, Move, LeanFile, set[str], float]] = []

        for _digest, group in by_digest.items():
            lead = group[0]
            common_frozen = set.intersection(*(set(r.frozen) for r in group))
            moves = enumerate_moves(lead.state, self.cfg.tactics, common_frozen, self.target, False, (set(self.cfg.protected_names) | ({d.name for d in self.orig.decls() if not d.is_private()} if self.cfg.protect_public else set())))
            if not moves:
                continue

            # Deterministic tabu intersection across the group: only skip moves deterministically
            # rejected by kernel/invariant/scope in ALL replicas of this state group.
            hard_tabu: set[str] | None = None
            for r in group:
                r_hard = {
                    desc
                    for tmap in r.tried.values()
                    for desc, out in tmap.items()
                    if out in ("kernel", "invariant", "inapplicable", "gpu_prefilter")
                }
                hard_tabu = r_hard if hard_tabu is None else (hard_tabu & r_hard)
            hard_tabu = hard_tabu or set()

            active_moves = [m for m in moves if m.describe() not in hard_tabu]
            if not active_moves:
                continue
            any_progress_possible = True

            batch = pack_candidate_batch_soa(
                lead.state,
                lead.soa,
                self.orig,
                self.target,
                active_moves,
                self.cfg,
                frozen=common_frozen,
                tabu_descriptions=hard_tabu,
            )
            B = batch.batch_size
            self.stats.proposed += B
            self.gpu_candidates_scored += B * len(group)

            # 1) `@oc.omnijit` Bitwise `fv_mask` Scope & Dual-Prime GF(p) AC Pre-Filter
            w_pref = run_prefilter_candidates(batch, via=self.via, use_ocompute=self.use_ocompute)
            self._record_witness(w_pref)
            legal_u32, _esc, fp_a1, _fp_a2, _ac_eq, _bag_ov = w_pref.value

            # Optional `:8790` oBorg collective pre-filter pass when opted in
            if self.oborg_client is not None and B > 0:
                self.oborg_client.dispatch_gf_prefilter(np.asarray(fp_a1, dtype=np.uint32))

            pruned_mask = legal_u32 == 0
            n_pruned = int(np.sum(pruned_mask))
            self.gpu_prefilter_pruned += n_pruned
            for idx_p in np.nonzero(pruned_mask)[0].tolist():
                mv_p = batch.moves[idx_p]
                for r in group:
                    r.tried.setdefault(mv_p.target, {})[mv_p.describe()] = "gpu_prefilter"
                    r.attempts[mv_p.target] = r.attempts.get(mv_p.target, 0) + 1

            if n_pruned == B:
                continue

            # 2) `@oc.omnijit` Fused Energy, Delta-E & Parallel-Tempering Metropolis Scoring
            rep_E = np.array([r.energy for r in group], dtype=np.float32)
            rep_T = np.array([max(1e-4, r.temp * cool) for r in group], dtype=np.float32)
            u_rand = self.rng.random((len(group), B), dtype=np.float32)

            w_score = run_score_and_select_batch(
                batch.cand_features,
                self.cfg,
                rep_E,
                rep_T,
                legal_u32.astype(np.float32),
                u_rand,
                via=self.via,
                use_ocompute=self.use_ocompute,
            )
            self._record_witness(w_score)
            cand_E, dE_mat, _prob_mat, acc_mat, _best_idx, _best_dE = w_score.value

            # 3) Select top-k GPU-accepted candidates per replica ranked by lowest dE (with jitter tie-break)
            for g_i, rep in enumerate(group):
                r_hard = {
                    desc
                    for tmap in rep.tried.values()
                    for desc, out in tmap.items()
                    if out in ("kernel", "invariant", "inapplicable", "gpu_prefilter")
                }
                acc_indices = np.nonzero(acc_mat[g_i] > 0.5)[0].tolist()
                acc_indices = [
                    j for j in acc_indices
                    if batch.candidates[j] is not None
                    and batch.moves[j].target not in rep.frozen
                    and batch.moves[j].describe() not in r_hard
                ]
                if not acc_indices:
                    self.stats.metropolis_rejects += 1
                    continue
                # Rank by expected gain -P(accept)/T_lean * (-dE) (architecture §1.1) + thermal jitter
                jitter = self.rng.uniform(0.0, 0.35 * max(0.05, float(rep_T[g_i])), size=len(acc_indices))
                def _step_key(item):
                    j, jit = item
                    de = float(dE_mat[g_i, j])
                    pw = _move_priority_weight(batch.moves[j], rep.state)
                    score = (de * pw) if de < 0.0 else (de / max(pw, 0.05))
                    return score + float(jit)
                ranked = sorted(zip(acc_indices, jitter), key=_step_key)
                picked_for_rep = 0
                for cand_j, _ in ranked:
                    if picked_for_rep >= self.top_k_check:
                        break
                    cand_file = batch.candidates[cand_j]
                    if cand_file is None:
                        continue
                    if check_invariants(self.orig, cand_file, self.target, self.cfg) is not None:
                        self.stats.invariant_rejects += 1
                        rep.tried.setdefault(batch.moves[cand_j].target, {})[batch.moves[cand_j].describe()] = "invariant"
                        continue
                    cached_res = self._peek_cache(cand_file.render())
                    if cached_res is not None and not cached_res.ok:
                        self.checker.hits += 1
                        rep.tried.setdefault(batch.moves[cand_j].target, {})[batch.moves[cand_j].describe()] = "kernel"
                        rep.attempts[batch.moves[cand_j].target] = rep.attempts.get(batch.moves[cand_j].target, 0) + 1
                        continue
                    picked_for_rep += 1
                    pending_checks.append((
                        rep,
                        batch.moves[cand_j],
                        cand_file,
                        batch.touched_sets[cand_j],
                        float(cand_E[cand_j]),
                    ))

        if not pending_checks:
            return any_progress_possible

        # 4) Farm surviving top-k `.lean` candidates across parallel `ClusterKernelChecker` workers!
        rendered_batch = [item[2].render() for item in pending_checks]
        verdicts = self._check_many(rendered_batch)

        committed_replicas: set[int] = set()
        for (rep, mv, cand_file, touched, cand_energy_val), verdict in zip(pending_checks, verdicts):
            if rep.idx in committed_replicas:
                continue
            if not verdict.ok:
                self.stats.kernel_rejects += 1
                rep.tried.setdefault(mv.target, {})[mv.describe()] = "kernel"
                rep.attempts[mv.target] = rep.attempts.get(mv.target, 0) + 1
                self.stats.bump(mv.kind, "kernel")
                continue

            # Recheck Metropolis on exact energy: the GPU score is float32 and can
            # disagree with `energy.py` enough to accept a move the sequential
            # annealer would reject.
            exact_E = energy(cand_file, self.cfg).total
            dE_real = exact_E - rep.energy
            temp = max(rep.temp, 1e-9)
            if dE_real > 0 and self.py_rng.random() >= math.exp(-dE_real / temp):
                self.stats.metropolis_rejects += 1
                self.stats.bump(mv.kind, "metropolis")
                continue

            # Commit first (highest-ranked) kernel-valid candidate for this replica!
            committed_replicas.add(rep.idx)
            rep.state = cand_file
            rep.soa = pack_proof_soa(cand_file, self.cfg)
            rep.energy = exact_E
            rep.tried.clear()
            for tname in touched:
                rep.attempts[tname] = 0
                rep.frozen.discard(tname)

            self.stats.accepted += 1
            self.stats.bump(mv.kind, "accepted")
            if exact_E < self.best_E:
                self.best = cand_file
                self.best_E = exact_E

            self._emit({
                "epoch": epoch,
                "replica": rep.idx,
                "T": round(rep.temp, 4),
                "move": mv.describe(),
                "outcome": "accepted",
                "dE": round(dE_real, 2),
                "E": round(exact_E, 2),
                "decls": cand_file.names(),
            })

        # 5) Periodic `@oc.omnijit` Parallel-Tempering Replica-Exchange Swaps
        if self.num_replicas >= 2 and (epoch + 1) % self.swap_interval == 0:
            self._attempt_replica_swaps(epoch)

        return True

    def _attempt_replica_swaps(self, epoch: int) -> None:
        parity = epoch % 2
        pairs = [(i, i + 1) for i in range(parity, self.num_replicas - 1, 2)]
        if not pairs:
            return
        ei = np.array([self.replicas[i].energy for i, _ in pairs], dtype=np.float32)
        ej = np.array([self.replicas[j].energy for _, j in pairs], dtype=np.float32)
        bi = np.array([1.0 / max(self.replicas[i].temp, 1e-6) for i, _ in pairs], dtype=np.float32)
        bj = np.array([1.0 / max(self.replicas[j].temp, 1e-6) for _, j in pairs], dtype=np.float32)
        ur = self.rng.random(len(pairs), dtype=np.float32)

        if HAS_OCOMPUTE and self.use_ocompute and self.via != "numpy":
            fn = gpgpu_replica_exchange_swaps if self.via == "auto" else gpgpu_replica_exchange_swaps.on(self.via)
            w_sw = fn(ei, ej, bi, bj, ur)
            self._record_witness(w_sw)
            _prob, swapped = w_sw.value
        else:
            _prob, swapped = numpy_replica_exchange_swaps(ei, ej, bi, bj, ur)

        for (i, j), do_swap in zip(pairs, np.asarray(swapped).tolist()):
            if int(do_swap) == 1:
                ri, rj = self.replicas[i], self.replicas[j]
                ri.state, rj.state = rj.state, ri.state
                ri.soa, rj.soa = rj.soa, ri.soa
                ri.energy, rj.energy = rj.energy, ri.energy
                ri.tried, rj.tried = rj.tried, ri.tried
                ri.frozen, rj.frozen = rj.frozen, ri.frozen
                ri.attempts, rj.attempts = rj.attempts, ri.attempts
                self.replica_swaps += 1

    def polish(self) -> None:
        """GPU-prescreened zero-temperature steepest/greedy descent with parallel batch checking."""
        state = self.best
        cur_soa = pack_proof_soa(state, self.cfg)
        cur_E = cur_soa.energy_total(self.cfg)
        calls_used = 0
        improved = True

        while improved and calls_used < self.cfg.polish_budget:
            improved = False
            moves = enumerate_moves(state, self.cfg.tactics, set(), self.target, False, (set(self.cfg.protected_names) | ({d.name for d in self.orig.decls() if not d.is_private()} if self.cfg.protect_public else set())))
            if not moves:
                break
            batch = pack_candidate_batch_soa(
                state,
                cur_soa,
                self.orig,
                self.target,
                moves,
                self.cfg,
            )
            self.gpu_candidates_scored += batch.batch_size
            w_pref = run_prefilter_candidates(batch, via=self.via, use_ocompute=self.use_ocompute)
            self._record_witness(w_pref)
            legal_u32 = w_pref.value[0]
            self.gpu_prefilter_pruned += int(np.sum(legal_u32 == 0))

            u_zeros = np.ones((1, batch.batch_size), dtype=np.float32)
            w_sc = run_score_and_select_batch(
                batch.cand_features,
                self.cfg,
                [cur_E],
                [1e-4],
                legal_u32.astype(np.float32),
                u_zeros,
                via=self.via,
                use_ocompute=self.use_ocompute,
            )
            self._record_witness(w_sc)
            cand_E_arr = w_sc.value[0]

            improving = []
            for idx in range(batch.batch_size):
                if int(legal_u32[idx]) != 1 or batch.candidates[idx] is None:
                    continue
                if float(cand_E_arr[idx]) >= cur_E - 1e-5:
                    continue
                if check_invariants(self.orig, batch.candidates[idx], self.target, self.cfg) is not None:
                    continue
                cached_res = self._peek_cache(batch.candidates[idx].render())
                if cached_res is not None and not cached_res.ok:
                    self.checker.hits += 1
                    continue
                improving.append(idx)
            def _polish_key(idx: int):
                mk = batch.moves[idx].kind
                tier = 0 if mk in {"delete_have", "delete_step", "inline_have", "unalias", "dedup", "delete_decl"} else (1 if mk != "automate_decl" else 2)
                return (tier, (float(cand_E_arr[idx]) - cur_E) * _move_priority_weight(batch.moves[idx], state))
            improving.sort(key=_polish_key)

            chunk = max(1, self.top_k_check)
            for start_k in range(0, len(improving), chunk):
                if calls_used >= self.cfg.polish_budget:
                    break
                slice_idx = improving[start_k : start_k + min(chunk, self.cfg.polish_budget - calls_used)]
                calls_used += len(slice_idx)
                verdicts = self._check_many([batch.candidates[j].render() for j in slice_idx])
                for j, v in zip(slice_idx, verdicts):
                    if v.ok:
                        cand_f = batch.candidates[j]
                        assert cand_f is not None
                        new_E = energy(cand_f, self.cfg).total
                        if new_E < cur_E - 1e-9:
                            self._emit({
                                "event": "polish",
                                "move": batch.moves[j].describe(),
                                "dE": round(new_E - cur_E, 2),
                                "E": round(new_E, 2),
                            })
                            state = cand_f
                            cur_soa = pack_proof_soa(state, self.cfg)
                            cur_E = new_E
                            improved = True
                            break
                if improved:
                    break

        self.best = state
        self.best_E = cur_E

    def run_witness(self, max_epochs: int | None = None, progress=None):
        """Run Parallel-Tempering GPGPU annealing and return a kernel-verified `Witness[LeanFile]`."""
        t0 = time.perf_counter()
        epochs = max(1, max_epochs if max_epochs is not None else max(1, self.cfg.steps // max(1, self.num_replicas * 2)))
        stagnant = 0
        prev_best = self.best_E

        for ep in range(epochs):
            ok = self.step_epoch(ep, epochs)
            if progress and ep % 5 == 0:
                progress(ep, self)
            if self.best_E < prev_best - 1e-9:
                prev_best = self.best_E
                stagnant = 0
            else:
                stagnant += 1
            if not ok:
                # Re-seed cold/trapped replicas from global best before stopping
                if self.best_E < max(r.energy for r in self.replicas) - 1e-9 and stagnant < 6:
                    best_soa = pack_proof_soa(self.best, self.cfg)
                    for r in self.replicas:
                        r.state = self.best.clone()
                        r.soa = best_soa if r.idx == 0 else pack_proof_soa(self.best, self.cfg)
                        r.energy = self.best_E
                        r.tried.clear()
                        r.frozen.clear()
                    continue
                break

        self.polish()
        wall_s = time.perf_counter() - t0
        self.checker.cache.save()
        if self._log:
            self._log.close()
            self._log = None

        return wrap_verified_proof_witness(
            self.orig,
            self.best,
            self.target,
            self.checker,
            self.cfg,
            prior_records=self.provenance_records,
            gpu_backend=self.via,
            gpu_candidates_scored=self.gpu_candidates_scored,
            gpu_prefilter_pruned=self.gpu_prefilter_pruned,
            replica_swaps=self.replica_swaps,
            wall_seconds=wall_s,
            force_fresh_kernel_check=True,
        )

    def run(self, max_epochs: int | None = None, progress=None) -> LeanFile:
        w = self.run_witness(max_epochs=max_epochs, progress=progress)
        return w.value


def anneal_gpgpu_cluster(
    start: LeanFile,
    target: str,
    checker: Checker,
    cfg: Config | None = None,
    *,
    via: str = "metal",
    num_replicas: int = 4,
    top_k_check: int = 4,
    max_epochs: int | None = None,
    use_ocompute: bool = True,
    oborg_url: str | None = None,
):
    """High-level entry point returning a verified `ocompute.Witness[LeanFile]`."""
    cfg = cfg or Config()
    oborg = OBorgCollectiveClient(oborg_url) if oborg_url else None
    engine = GPGPUAnnealer(
        start,
        target,
        checker,
        cfg,
        via=via,
        num_replicas=num_replicas,
        top_k_check=top_k_check,
        use_ocompute=use_ocompute,
        oborg_client=oborg,
    )
    return engine.run_witness(max_epochs=max_epochs)
