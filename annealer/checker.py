"""Kernel oracles: does Lean accept this file?

FileChecker  -- writes the file into your Lake project and runs `lake env lean`.
                Simple and robust; pays the import cost on every check.
ReplChecker  -- talks to leanprover-community/repl, loading the imports once.
                Avoids the import cost per check. EXPERIMENTAL: run against a live
                REPL only by scripts/stress.py (2026-12-30), see README.
MockChecker  -- a Python predicate, for tests.

All checkers share an on-disk cache keyed by toolchain identity plus the SHA-256
of the full source.
"""
from __future__ import annotations

import hashlib
import json
import os
import select
import signal
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


@dataclass
class CheckResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    seconds: float = 0.0
    cached: bool = False


class Cache:
    def __init__(self, path: Path | None):
        self.path = path
        self.data: dict[str, dict] = {}
        if path and path.exists():
            try:
                self.data = json.loads(path.read_text())
            except json.JSONDecodeError:
                self.data = {}

    def get(self, key: str) -> CheckResult | None:
        v = self.data.get(key)
        return CheckResult(v["ok"], v["errors"], 0.0, True) if v else None

    def put(self, key: str, r: CheckResult) -> None:
        self.data[key] = {"ok": r.ok, "errors": r.errors[:5]}

    def save(self) -> None:
        if self.path:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data))
            tmp.replace(self.path)


SORRY_RE = re.compile(r"declaration uses 'sorry'")


class Checker:
    def __init__(self, cache_path: Path | None = None):
        self.cache = Cache(cache_path)
        self.calls = 0
        self.hits = 0
        self.seconds = 0.0
        self.cache_salt = ""

    def cache_key(self, src: str) -> str:
        return hashlib.sha256((self.cache_salt + "\0" + src).encode()).hexdigest()

    def check(self, src: str) -> CheckResult:
        key = self.cache_key(src)
        hit = self.cache.get(key)
        if hit is not None:
            self.hits += 1
            return hit
        t0 = time.time()
        r = self._check(src)
        r.seconds = time.time() - t0
        self.calls += 1
        self.seconds += r.seconds
        self.cache.put(key, r)
        if self.calls % 20 == 0:
            self.cache.save()
        return r

    def _check(self, src: str) -> CheckResult:  # pragma: no cover
        raise NotImplementedError

    def close(self) -> None:
        self.cache.save()


class MockChecker(Checker):
    def __init__(self, predicate: Callable[[str], bool]):
        super().__init__(None)
        self.predicate = predicate

    def _check(self, src: str) -> CheckResult:
        ok = self.predicate(src)
        return CheckResult(ok, [] if ok else ["mock rejection"])


def parse_lean_output(out: str, returncode: int) -> CheckResult:
    errors = [l for l in out.splitlines() if ": error:" in l or l.startswith("error:")]
    if SORRY_RE.search(out):
        errors.append("uses sorry")
    ok = returncode == 0 and not errors
    if not ok and not errors:
        errors = [out.strip()[-500:] or f"exit code {returncode}"]
    return CheckResult(ok, errors)


class FileChecker(Checker):
    """`lake env lean <file>` inside a Lake project (or bare `lean` if project is None)."""

    def __init__(self, project: Path | None, timeout: float = 120.0, cache_path: Path | None = None):
        super().__init__(cache_path)
        self.project = Path(project).resolve() if project else None
        self.timeout = timeout
        self._owns_workdir = False
        if self.project:
            self.workdir = self.project / ".annealer_tmp"
            self.workdir.mkdir(exist_ok=True)
        else:
            self.workdir = Path(tempfile.mkdtemp(prefix="annealer_"))
            self._owns_workdir = True
        self.cmd = self._find_cmd()
        self.cache_salt = self._cache_salt()

    def _find_cmd(self) -> list[str]:
        if self.project and (self.project / "lakefile.lean").exists() or (
            self.project and (self.project / "lakefile.toml").exists()
        ):
            lake = shutil.which("lake") or os.path.expanduser("~/.elan/bin/lake")
            return [lake, "env", "lean"]
        lean = shutil.which("lean") or os.path.expanduser("~/.elan/bin/lean")
        return [lean]

    def _cache_salt(self) -> str:
        version = ""
        try:
            p = subprocess.run(self.cmd[:1] + ["--version"], capture_output=True, text=True, timeout=10)
            version = (p.stdout or p.stderr).strip()
        except (OSError, subprocess.TimeoutExpired):
            version = "unknown"
        project = str(self.project) if self.project else ""
        return f"file|{project}|{' '.join(self.cmd)}|{version}"

    def _check(self, src: str) -> CheckResult:
        h = hashlib.sha256(src.encode()).hexdigest()[:16]
        path = self.workdir / f"Check_{h}.lean"
        path.write_text(src)
        try:
            p = subprocess.run(
                self.cmd + [str(path)],
                cwd=self.project or self.workdir,
                capture_output=True,
                text=True,
                timeout=self.timeout,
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

    def close(self) -> None:
        super().close()
        if self._owns_workdir:
            shutil.rmtree(self.workdir, ignore_errors=True)
            self._owns_workdir = False


class ReplChecker(Checker):
    """Uses https://github.com/leanprover-community/repl with per-check timeout & auto-respawn.

    The file's header (everything before the first theorem) is sent once to
    build an environment; each check sends the remainder against it.
    If a heavy tactic exceeds `timeout`, the stuck REPL subprocess is killed
    and transparently respawned.
    """

    def __init__(self, project: Path, header: str, repl_bin: Path, timeout: float = 120.0,
                 cache_path: Path | None = None, init_timeout: float = 90.0,
                 max_heartbeats: int | None = None):
        super().__init__(cache_path)
        self.project = Path(project).resolve()
        self.timeout = timeout
        self.init_timeout = max(timeout, init_timeout)
        self.header = header
        self.max_heartbeats = max_heartbeats
        self.repl_bin = Path(repl_bin).expanduser().resolve()
        if not self.repl_bin.exists():
            raise FileNotFoundError(f"REPL binary not found: {self.repl_bin} (run `lake build` in the repl checkout)")
        self.proc = None
        self.env = None
        self._stderr_thread: threading.Thread | None = None
        self.cache_salt = (
            f"repl|{self.project}|{self.repl_bin}|{hashlib.sha256(self.header.encode()).hexdigest()}"
        )
        self._spawn()

    def _spawn(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait(timeout=2)
            except Exception:
                pass
        lake = shutil.which("lake") or os.path.expanduser("~/.elan/bin/lake")
        env = {
            **os.environ,
            "OMP_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "VECLIB_MAXIMUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
        }
        self.proc = subprocess.Popen(
            [lake, "env", str(self.repl_bin)],
            cwd=self.project,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=env,
            start_new_session=True,
        )
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()
        resp = self._send({"cmd": self.header}, wait_timeout=self.init_timeout)
        if "env" not in resp:
            raise RuntimeError(f"REPL failed to load header: {resp}")
        self.env = resp["env"]

    def _drain_stderr(self) -> None:
        proc = self.proc
        if proc is None or proc.stderr is None:
            return
        try:
            while proc.stderr.read(65536):
                pass
        except Exception:
            return

    def _send(self, obj: dict, wait_timeout: float | None = None) -> dict:
        assert self.proc is not None and self.proc.stdin and self.proc.stdout
        limit = self.timeout if wait_timeout is None else wait_timeout
        deadline = time.monotonic() + limit
        payload = (json.dumps(obj) + "\n\n").encode("utf-8")
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()
        fd = self.proc.stdout.fileno()
        raw_buf = b""
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"REPL check timed out after {limit:.1f}s")
            ready, _, _ = select.select([fd], [], [], rem)
            if not ready:
                raise TimeoutError(f"REPL check timed out after {limit:.1f}s")
            chunk = os.read(fd, 65536)
            if not chunk:
                raise RuntimeError("REPL exited")
            raw_buf += chunk
            norm = raw_buf.replace(b"\r\n", b"\n")
            if b"\n\n" in norm:
                first_para = norm.split(b"\n\n", 1)[0].decode("utf-8", errors="replace").strip()
                if first_para:
                    return json.loads(first_para)

    def _check(self, src: str) -> CheckResult:
        if not src.startswith(self.header):
            return CheckResult(False, ["header changed; REPL env invalid"])
        body = src[len(self.header):]
        cmd_payload = (f"set_option maxHeartbeats {self.max_heartbeats}\n" + body) if self.max_heartbeats else body
        try:
            resp = self._send({"cmd": cmd_payload, "env": self.env}, wait_timeout=self.timeout)
        except TimeoutError as exc:
            self._spawn()
            return CheckResult(False, [str(exc)])
        except Exception as exc:
            self._spawn()
            return CheckResult(False, [f"REPL error: {exc}"])
        msgs = resp.get("messages", [])
        errors = [m.get("data", "") for m in msgs if m.get("severity") == "error"]
        if resp.get("sorries") or any(SORRY_RE.search(m.get("data", "")) for m in msgs):
            errors.append("uses sorry")
        return CheckResult(not errors, errors)

    def close(self) -> None:
        super().close()
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except Exception:
                self.proc.kill()
