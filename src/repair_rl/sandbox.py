"""Run untrusted candidate code against assert-style tests in a child process.

Isolation is a separate interpreter with CPU, memory and file-size limits, a
scratch working directory, a stripped environment and a wall-clock kill. It is
not a security boundary against a determined adversary (there is no network or
filesystem namespace); run training inside a disposable VM or container.
"""

from __future__ import annotations

import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass

# Runs inside the child. Fixed code: the candidate arrives as data on stdin.
_RUNNER = r"""
import json, os, resource, signal, sys

nonce = sys.argv[1]
payload = json.loads(sys.stdin.read())
tests = payload["tests"]

mem = payload["memory_bytes"]
resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
resource.setrlimit(resource.RLIMIT_CPU, (payload["cpu_seconds"], payload["cpu_seconds"]))
resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

# Candidate prints go nowhere; only the runner writes to the real stdout.
_out = sys.stdout
sys.stdout = open(os.devnull, "w")
sys.stderr = sys.stdout


def _emit(results, error=None):
    _out.write("\n" + nonce + json.dumps({"results": results, "error": error}) + "\n")
    _out.flush()


class _Timeout(BaseException):
    pass


def _on_alarm(signum, frame):
    raise _Timeout()


signal.signal(signal.SIGALRM, _on_alarm)
limit = payload["per_test_seconds"]
ns = {"__name__": "__candidate__"}

try:
    signal.setitimer(signal.ITIMER_REAL, limit)
    exec(payload["setup"], ns)
    exec(payload["code"], ns)
    signal.setitimer(signal.ITIMER_REAL, 0)
except BaseException as e:
    signal.setitimer(signal.ITIMER_REAL, 0)
    _emit([False] * len(tests), type(e).__name__ + ": " + str(e)[:200])
    os._exit(0)

results = []
for test in tests:
    try:
        signal.setitimer(signal.ITIMER_REAL, limit)
        exec(test, ns)
        ok = True
    except BaseException:
        ok = False
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    results.append(ok)

_emit(results)
os._exit(0)
"""


@dataclass(frozen=True)
class RunResult:
    results: list[bool]          # one entry per test, in order
    error: str | None = None     # set when the candidate failed to load or run at all
    timed_out: bool = False

    @property
    def all_passed(self) -> bool:
        return bool(self.results) and all(self.results)


def run_tests(
    code: str,
    tests: list[str],
    setup: str = "",
    *,
    per_test_seconds: float = 2.0,
    memory_mb: int = 512,
) -> RunResult:
    """Execute `code`, then each test; a test passes if it raises nothing."""
    failed = [False] * len(tests)
    budget = per_test_seconds * (len(tests) + 1) + 3.0
    nonce = secrets.token_hex(16)
    payload = json.dumps({
        "code": code,
        "setup": setup,
        "tests": tests,
        "per_test_seconds": per_test_seconds,
        "memory_bytes": memory_mb << 20,
        "cpu_seconds": int(budget) + 1,
    })

    with tempfile.TemporaryDirectory(prefix="repair_rl_") as scratch:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", _RUNNER, nonce],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=scratch,
            env={"PATH": "/usr/bin:/bin", "HOME": scratch},
            start_new_session=True,
            text=True,
        )
        try:
            stdout, _ = proc.communicate(payload, timeout=budget)
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            proc.communicate()
            return RunResult(failed, error="timeout", timed_out=True)
        finally:
            _kill_group(proc)  # reap anything the candidate left running

    for line in reversed(stdout.splitlines()):
        if line.startswith(nonce):
            try:
                report = json.loads(line[len(nonce):])
            except json.JSONDecodeError:
                break
            results = [bool(r) for r in report.get("results", [])]
            if len(results) == len(tests):
                return RunResult(results, error=report.get("error"))
            break
    return RunResult(failed, error="no result (crashed or killed)")


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
