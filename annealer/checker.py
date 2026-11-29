"""Kernel oracles: does Lean accept this file?

FileChecker  -- writes the file into your Lake project and runs `lake env lean`.
                Simple and robust; pays the import cost on every check.
ReplChecker  -- talks to leanprover-community/repl, loading the imports once.
                Much faster with Mathlib. EXPERIMENTAL: untested against a live
                REPL, see README.
MockChecker  -- a Python predicate, for tests.

All checkers share an on-disk cache keyed by the SHA-256 of the full source.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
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

    def check(self, src: str) -> CheckResult:
        key = hashlib.sha256(src.encode()).hexdigest()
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
    errors = [l for l in out.splitlines() if ": error" in l or l.startswith("error")]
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
        if self.project:
            self.workdir = self.project / ".annealer_tmp"
            self.workdir.mkdir(exist_ok=True)
        else:
            self.workdir = Path(tempfile.mkdtemp(prefix="annealer_"))
        self.cmd = self._find_cmd()

    def _find_cmd(self) -> list[str]:
        if self.project and (self.project / "lakefile.lean").exists() or (
            self.project and (self.project / "lakefile.toml").exists()
        ):
            lake = shutil.which("lake") or os.path.expanduser("~/.elan/bin/lake")
            return [lake, "env", "lean"]
        lean = shutil.which("lean") or os.path.expanduser("~/.elan/bin/lean")
        return [lean]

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
        finally:
            path.unlink(missing_ok=True)


class ReplChecker(Checker):
    """EXPERIMENTAL. Uses https://github.com/leanprover-community/repl.

    The file's header (everything before the first theorem) is sent once to
    build an environment; each check sends the remainder against it.
    `repl_bin` is the built REPL executable (repl/.lake/build/bin/repl), run
    from the project root under `lake env` so it can find the project's imports.
    The REPL must be built with the same Lean toolchain as the project.
    """

    def __init__(self, project: Path, header: str, repl_bin: Path, timeout: float = 120.0,
                 cache_path: Path | None = None):
        super().__init__(cache_path)
        self.project = Path(project).resolve()
        self.timeout = timeout
        self.header = header
        repl_bin = Path(repl_bin).expanduser().resolve()
        if not repl_bin.exists():
            raise FileNotFoundError(f"REPL binary not found: {repl_bin} (run `lake build` in the repl checkout)")
        lake = shutil.which("lake") or os.path.expanduser("~/.elan/bin/lake")
        self.proc = subprocess.Popen(
            [lake, "env", str(repl_bin)],
            cwd=self.project,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        resp = self._send({"cmd": header})
        if "env" not in resp:
            raise RuntimeError(f"REPL failed to load header: {resp}")
        self.env = resp["env"]

    def _send(self, obj: dict) -> dict:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(obj) + "\n\n")
        self.proc.stdin.flush()
        buf = []
        while True:
            line = self.proc.stdout.readline()
            if line == "":
                raise RuntimeError("REPL exited")
            if line.strip() == "" and buf:
                break
            buf.append(line)
        return json.loads("".join(buf))

    def _check(self, src: str) -> CheckResult:
        if not src.startswith(self.header):
            return CheckResult(False, ["header changed; REPL env invalid"])
        body = src[len(self.header):]
        resp = self._send({"cmd": body, "env": self.env})
        msgs = resp.get("messages", [])
        errors = [m.get("data", "") for m in msgs if m.get("severity") == "error"]
        if resp.get("sorries") or any(SORRY_RE.search(m.get("data", "")) for m in msgs):
            errors.append("uses sorry")
        return CheckResult(not errors, errors)

    def close(self) -> None:
        super().close()
        if self.proc.poll() is None:
            self.proc.kill()
