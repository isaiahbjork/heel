"""The hub runs Watch (fixed cameras -> PROTOCOL.md "External cameras (contract v1)") like DimOS and the agent:

    python -m go2hub --watch on|off      (env GO2HUB_WATCH; default: on when Watch is installed, else off)

Watch is a separate project (Apache-2.0, its own repo and venv). Found at GO2HUB_WATCH_DIR, else ~/watch, with its
venv python at <dir>/.venv/bin/python. Command `<python> -u -m watch --hub http://127.0.0.1:<hub port> --port
<watch port>` from that directory, own process group; Watch port = GO2HUB_WATCH_PORT, else hub port + 24 (8766 ->
8790), loopback only. Watch registers its camera(s) with the hub every 10 s, so a hub restart re-lists them.
Log go2hub/captures/watch.log, PID go2hub/captures/watch.pid. Crash -> restart after 2/4/8/16/30 s; hub exit ->
SIGTERM the group, SIGKILL after 5 s. A missing or busy camera is Watch's problem: it keeps retrying and stays up;
the hub never waits on it. Not installed -> nothing runs, state.watch is null, nothing in any UI.
Watch also gets --hub-dispatch (role "watch" agent tasks: the Send robot button, rules with action dispatch, auto
mode) unless GO2HUB_WATCH_DISPATCH=off; the pairing code goes in WATCH_HUB_CODE in its environment, never argv.
Test double: GO2HUB_WATCH_CMD ("{port}", "{watch_port}") replaces the command.
"""
from __future__ import annotations

import os
from pathlib import Path

from .dimosproc import CAPTURES, DimosProc


def find_watch() -> tuple[Path, str] | None:
    """(Watch dir, its python) or None when Watch is not installed."""
    d = Path(os.environ.get("GO2HUB_WATCH_DIR") or Path.home() / "watch").expanduser()
    py = d / ".venv" / "bin" / "python"
    if (d / "watch" / "__main__.py").exists() and py.exists():
        return d, str(py)
    return None


def default_mode() -> str:
    env = os.environ.get("GO2HUB_WATCH")
    if env in ("on", "off"):
        return env
    return "on" if find_watch() or os.environ.get("GO2HUB_WATCH_CMD") else "off"


class WatchProc(DimosProc):
    LABEL = "Watch"

    def __init__(self, port: int, mode: str = "on", cmd=None, hub_code: str | None = None, **kw):
        self.hub_code = hub_code
        env_cmd = os.environ.get("GO2HUB_WATCH_CMD")
        self.watch_port = int(os.environ.get("GO2HUB_WATCH_PORT") or port + 24)
        if cmd is None and env_cmd:
            cmd = env_cmd.format(port=port, watch_port=self.watch_port).split()
        found = find_watch()
        self.dir = found[0] if found else None
        super().__init__(port, mode="dry" if mode == "on" else "off", code=None, cmd=cmd,
                         python=found[1] if found else None, cwd=kw.pop("cwd", self.dir),
                         log_path=kw.pop("log_path", CAPTURES / "watch.log"),
                         pid_path=kw.pop("pid_path", CAPTURES / "watch.pid"), others=lambda own: [], **kw)
        self.python = found[1] if found else None  # never DimosProc's fallback (the DimOS venv)

    @property
    def can_drive(self) -> bool:
        return False

    def info(self) -> dict:
        d = super().info()
        for k in ("proc_mode", "can_drive"):
            d.pop(k, None)
        d["mode"] = "off" if self.mode == "off" else "on"
        d["running"] = self.state == "running"
        d["url"] = f"http://127.0.0.1:{self.watch_port}/"
        return d

    async def set_mode(self, mode: str):
        return await super().set_mode("dry" if mode == "on" else mode)

    def _reap_stale(self) -> None:
        """A Watch left over from a hub that died hard (PID file, same hub port): stop it before starting ours."""
        import signal
        import subprocess
        try:
            pid = int(self.pid_path.read_text().strip())
            cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True,
                                 timeout=2).stdout
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        if "-m watch" in cmd and f"127.0.0.1:{self.port}" in cmd:
            try:
                os.killpg(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        self._clear_pid(pid)

    def _command(self) -> list[str] | None:
        if self._cmd is not None:
            return list(self._cmd(self.proc_mode)) if callable(self._cmd) else list(self._cmd)
        if not self.python:
            return None
        c = [self.python, "-u", "-m", "watch", "--hub", f"http://127.0.0.1:{self.port}",
             "--port", str(self.watch_port)]
        if os.environ.get("GO2HUB_WATCH_DISPATCH", "on") != "off":  # Watch may ask the agent to look (role watch):
            # only on a user's act (Send robot button, a rule with action dispatch, auto mode); never moves the dog
            c += ["--hub-dispatch", f"ws://127.0.0.1:{self.port}/ws"]
        return c

    async def _spawn(self, cmd: list[str]) -> None:
        # the pairing code (role "watch" is paired like a pilot) goes in the environment, never argv
        old = os.environ.get("WATCH_HUB_CODE")
        try:
            if self.hub_code:
                os.environ["WATCH_HUB_CODE"] = self.hub_code
            await super()._spawn(cmd)
        finally:
            if old is None:
                os.environ.pop("WATCH_HUB_CODE", None)
            else:
                os.environ["WATCH_HUB_CODE"] = old

    async def _run(self) -> None:
        if self._command() is None:  # not installed: say so once, never loop
            self.state, self.last_error = "failed", "Watch not installed (GO2HUB_WATCH_DIR or ~/watch with .venv)"
            self._changed()
            return
        await super()._run()
