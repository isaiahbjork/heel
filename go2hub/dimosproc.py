"""DimOS lifecycle (PROTOCOL.md "DimOS lifecycle"): the hub starts, watches and stops the go2dimos planner itself.

  python -m go2hub --dimos dry     # default: Plan only (the hub drops DimOS's moves)
  python -m go2hub --dimos drive   # DimOS drives on a goal (needs the pairing code: --allow-motion / --require-code)
  python -m go2hub --dimos off     # nothing started; an app can still start it (dimos_mode)

`mode` is the hub's gate (PROTOCOL.md "Control rules v2 + instant Plan/Drive"): with a pairing code the process always runs
drive-capable (`--drive`) and dry <-> drive only flips the gate, no restart. Without a code it runs dry.
The planner is `<venv python> -m go2dimos.run --hub http://127.0.0.1:<port> [--drive]`, run from this checkout's
the repo root in its own process group. The pairing code goes in the environment (GO2DIMOS_CODE), not argv, so it
does not show in `ps`. Output goes to go2hub/captures/dimos.log, the PID to go2hub/captures/dimos.pid.
Crash -> restart after 2, 4, 8 .. 30 s (reset after 60 s up). Hub exit -> SIGTERM to the group, SIGKILL after 5 s.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import signal
import time
from pathlib import Path

log = logging.getLogger("go2hub.dimos")

APP_DIR = Path(__file__).resolve().parent.parent  # repo root
CAPTURES = Path(__file__).resolve().parent / "captures"
MODES = ("off", "dry", "drive")


def find_python() -> str | None:
    """DimOS venv: GO2HUB_DIMOS_PY, else this checkout's .venv (scripts/rebuild_venv.sh)."""
    env = os.environ.get("GO2HUB_DIMOS_PY")
    if env:
        return env
    for p in (APP_DIR / ".venv/bin/python",):
        if p.exists():
            return str(p)
    return None


OTHER_RE = re.compile(r"go2dimos\.run|-m dimos(\.| |$)|/bin/dimos( |$)")


def other_dimos(own: set[int] = frozenset()) -> list[tuple[int, str]]:
    """DimOS processes on this Mac that are not ours. DimOS runs one Coordinator per zenoh bus (= per Mac): a
    second one disturbs the first (found 2026-12-11: it knocked the live planner's workers out), so the hub does not
    start one while another runs."""
    import subprocess
    try:
        out = subprocess.run(["ps", "-axo", "pid=,pgid=,command="], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    me = os.getpid()
    found = []
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        pid, pgid, cmd = int(parts[0]), int(parts[1]), parts[2]
        if pid == me or pid in own or pgid in own or "pytest" in cmd:
            continue
        exe = cmd.split(None, 1)[0].lower()
        if ("python" in exe or exe.endswith("/dimos")) and OTHER_RE.search(cmd):
            found.append((pid, cmd[:160]))
    return found


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class DimosProc:
    """One supervised planner process. `cmd` (tests) replaces the go2dimos command line."""
    LABEL = "DimOS"  # log banner (go2hub/agentproc.py reuses this class for the agent)

    def __init__(self, port: int, mode: str = "dry", code: str | None = None, python: str | None = None,
                 log_path: Path | None = None, pid_path: Path | None = None, cmd=None, cwd: Path | None = None,
                 backoff=(2.0, 4.0, 8.0, 16.0, 30.0), stable_s=60.0, others=None):
        if mode not in MODES:
            raise ValueError(f"dimos mode {mode!r}")
        self.port, self.code = port, code
        self.mode = "dry" if mode == "drive" and not code else mode
        self.python = python or find_python()
        self.log_path = log_path or CAPTURES / "dimos.log"
        self.pid_path = pid_path or CAPTURES / "dimos.pid"
        env_cmd = os.environ.get("GO2HUB_DIMOS_CMD")  # tests / Simulator: a stand-in planner, "{port}" "{mode}" "{drive}"
        if cmd is None and env_cmd:
            cmd = lambda mode: env_cmd.format(port=port, mode=mode, drive="--drive" if mode == "drive" else "").split()  # noqa: E731
        # what the process runs as: drive-capable whenever the hub has a code (the gate is self.mode)
        self._cmd, self.cwd = cmd, cwd or APP_DIR
        self.backoff, self.stable_s = backoff, stable_s
        # who else runs DimOS on this Mac; the real command checks by default, fake test commands do not
        self._others = others if others is not None else (other_dimos if cmd is None else (lambda own: []))
        self.proc: asyncio.subprocess.Process | None = None
        self.state = "stopped"  # stopped | starting | running | restarting | blocked | failed
        self.restarts = 0
        self.last_exit: int | None = None
        self.last_error: str | None = None
        self.started_at: float | None = None
        self._task: asyncio.Task | None = None
        self._wake = asyncio.Event()
        self._fails = 0
        self.on_change = None  # callable(), set by the hub to push state
        if mode == "drive" and not code:
            self.last_error = "drive needs the pairing code (start the hub with --allow-motion): running dry"

    # public ---------------------------------------------------------------------------------------------
    @property
    def can_drive(self) -> bool:
        return self.code is not None

    @property
    def proc_mode(self) -> str:
        return "drive" if self.can_drive else "dry"

    def info(self) -> dict:
        return {"mode": self.mode, "proc_mode": self.proc_mode, "state": self.state, "pid": self.proc.pid if self.proc else None,
                "restarts": self.restarts, "last_exit": self.last_exit, "last_error": self.last_error,
                "up_s": round(time.monotonic() - self.started_at, 1) if self.started_at and self.state == "running" else None,
                "can_drive": self.can_drive}

    def start(self) -> None:
        if self._task is None:
            self._reap_stale()
            self._task = asyncio.create_task(self._run())

    def _reap_stale(self) -> None:
        """A DimOS left over from a hub that died hard (PID file, same hub port): stop it, or there would be two
        planners. Only a process whose command line is go2dimos.run for this port is touched."""
        try:
            pid = int(self.pid_path.read_text().strip())
        except (OSError, ValueError):
            return
        import subprocess
        try:
            cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True,
                                 timeout=2).stdout
        except (OSError, subprocess.SubprocessError):
            return
        if "go2dimos.run" in cmd and f"127.0.0.1:{self.port}" in cmd:
            log.warning("stopping DimOS pid %d left over from an earlier hub on port %d", pid, self.port)
            for sig, wait in ((signal.SIGTERM, 5.0), (signal.SIGKILL, 1.0)):
                try:
                    os.killpg(pid, sig)
                except (ProcessLookupError, PermissionError):
                    try:
                        os.kill(pid, sig)
                    except (ProcessLookupError, PermissionError):
                        break
                end = time.monotonic() + wait
                while time.monotonic() < end and _alive(pid):
                    time.sleep(0.1)
                if not _alive(pid):
                    break
        self._clear_pid(pid)

    async def set_mode(self, mode: str) -> tuple[bool, str | None]:
        if mode not in MODES:
            return False, "mode is off, dry or drive"
        if mode == "drive" and not self.can_drive:
            return False, "the hub has no pairing code: start it with --allow-motion"
        if mode == self.mode and (mode == "off" or self.state in ("running", "starting")):
            return True, None
        was = self.mode
        log.info("dimos mode %s -> %s%s", was, mode, " (gate only, no restart)" if "off" not in (was, mode) else "")
        self.mode = mode
        if "off" not in (was, mode):  # Plan <-> Drive: the hub's gate, the process keeps running
            if self.state in ("blocked", "failed", "restarting"):
                self._wake.set()  # an app tap retries a blocked / failed start at once
            self._changed()
            return True, None
        self._fails = 0
        if mode == "off":
            await self._kill()
        self._wake.set()
        self._changed()
        return True, None

    async def close(self) -> None:
        self.mode = "off"
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        await self._kill()

    # internals ------------------------------------------------------------------------------------------
    def _changed(self) -> None:
        if self.on_change:
            try:
                self.on_change()
            except Exception:
                log.debug("on_change failed", exc_info=True)

    def _command(self) -> list[str] | None:
        if self._cmd is not None:
            return list(self._cmd(self.proc_mode)) if callable(self._cmd) else list(self._cmd)
        if not self.python:
            return None
        c = [self.python, "-u", "-m", "go2dimos.run", "--hub", f"http://127.0.0.1:{self.port}"]
        if self.proc_mode == "drive":
            c.append("--drive")
        return c

    async def _run(self) -> None:
        while True:
            if self.mode == "off":
                self.state = "stopped"
                self._changed()
                self._wake.clear()
                await self._wake.wait()
                continue
            cmd = self._command()
            if cmd is None:
                self.state, self.last_error = "failed", "no DimOS venv (.venv); set GO2HUB_DIMOS_PY"
                log.error(self.last_error)
                self._changed()
                self._wake.clear()
                await self._wake.wait()
                continue
            others = self._others({self.proc.pid} if self.proc else set())
            if others:
                pid, cmd = others[0]
                self.state = "blocked"
                self.last_error = (f"another DimOS runs on this Mac (pid {pid}); only one per Mac (zenoh bus). "
                                   f"Stop it, the hub starts its own within 10 s")
                log.warning("%s: %s", self.last_error, cmd)
                self._changed()
                await self._sleep_or_wake(10.0)
                continue
            self.state = "starting"
            self._changed()
            try:
                await self._spawn(cmd)
            except OSError as e:
                self.state, self.last_error = "failed", f"start failed: {e}"
                log.error(self.last_error)
                self._changed()
                await self._sleep_or_wake(self.backoff[-1])
                continue
            self.state, self.started_at = "running", time.monotonic()
            self._changed()
            p = self.proc
            rc = await p.wait()
            up = time.monotonic() - (self.started_at or time.monotonic())
            if self.proc is p:
                self.proc = None
            self._clear_pid(p.pid)
            if self.mode == "off":  # stopped on purpose
                continue
            self.last_exit = rc
            self.last_error = f"exited with code {rc} after {up:.0f} s"
            self._fails = 0 if up >= self.stable_s else self._fails + 1
            wait = self.backoff[min(self._fails, len(self.backoff) - 1)]
            self.restarts += 1
            self.state = "restarting"
            log.warning("dimos %s; restart in %.0f s (see %s)", self.last_error, wait, self.log_path)
            self._changed()
            await self._sleep_or_wake(wait)

    async def _sleep_or_wake(self, s: float) -> None:
        self._wake.clear()
        try:
            await asyncio.wait_for(self._wake.wait(), s)
        except asyncio.TimeoutError:
            pass

    async def _spawn(self, cmd: list[str]) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env.pop("GO2DIMOS_CODE", None)
        if self.code:
            env["GO2DIMOS_CODE"] = self.code  # run.py reads it; never on the command line
        env["PYTHONUNBUFFERED"] = "1"
        with open(self.log_path, "ab") as lf:
            lf.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} go2hub starts {self.LABEL} ({self.mode}, process {self.proc_mode}): "
                     f"{' '.join(cmd)}\n".encode())
            lf.flush()
            self.proc = await asyncio.create_subprocess_exec(
                *cmd, cwd=str(self.cwd), env=env, stdin=asyncio.subprocess.DEVNULL, stdout=lf,
                stderr=asyncio.subprocess.STDOUT, start_new_session=True)
        self.pid_path.write_text(f"{self.proc.pid}\n")
        log.info("%s started (%s), pid %d, log %s", self.LABEL, self.mode, self.proc.pid, self.log_path)

    def _clear_pid(self, pid: int) -> None:
        """Remove the PID file only if it still names `pid` (a mode switch may already have written the next)."""
        try:
            if self.pid_path.read_text().strip() == str(pid):
                self.pid_path.unlink()
        except OSError:
            pass

    async def _kill(self) -> None:
        p = self.proc
        if p is None or p.returncode is not None:
            return
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            await asyncio.wait_for(p.wait(), 5.0)
        except asyncio.TimeoutError:
            log.warning("dimos pid %d ignored SIGTERM: SIGKILL", p.pid)
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            await p.wait()
        self._clear_pid(p.pid)
