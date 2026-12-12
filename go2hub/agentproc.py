"""The hub supervises the go2agent process like DimOS (go2hub/dimosproc.py): `--agent on|off` (env GO2HUB_AGENT,
default off). Command `<this python> -u -m go2agent --hub http://127.0.0.1:<port>` from the repo root, own process
group, pairing code in env GO2AGENT_CODE (not argv). Log go2hub/captures/agent.log, PID go2hub/captures/agent.pid.
Crash -> restart after 2/4/8/16/30 s; hub exit -> SIGTERM the group, SIGKILL after 5 s.
The Anthropic key is read by the agent itself from ~/.anthropic_api_key; the hub never touches it.
Test double: GO2HUB_AGENT_CMD ("{port}") replaces the command.
"""
from __future__ import annotations

import os
import sys

from .dimosproc import CAPTURES, DimosProc


class AgentProc(DimosProc):
    LABEL = "go2agent"

    def __init__(self, port: int, mode: str = "on", code: str | None = None, cmd=None, **kw):
        env_cmd = os.environ.get("GO2HUB_AGENT_CMD")
        if cmd is None and env_cmd:
            cmd = env_cmd.format(port=port).split()
        super().__init__(port, mode="dry" if mode == "on" else "off", code=code, cmd=cmd,
                         log_path=kw.pop("log_path", CAPTURES / "agent.log"),
                         pid_path=kw.pop("pid_path", CAPTURES / "agent.pid"), others=lambda own: [], **kw)
        self.python = kw.get("python") or sys.executable  # the hub's venv (.venv-cam) has anthropic
        self.last_error = None

    @property
    def can_drive(self) -> bool:  # not used for the agent; keeps DimosProc's info() honest
        return False

    def info(self) -> dict:
        d = super().info()
        d["mode"] = "off" if self.mode == "off" else "on"
        d.pop("proc_mode", None)
        d.pop("can_drive", None)
        return d

    async def set_mode(self, mode: str):
        return await super().set_mode("dry" if mode == "on" else mode)

    def _reap_stale(self) -> None:
        import signal
        import subprocess
        try:
            pid = int(self.pid_path.read_text().strip())
            cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True,
                                 timeout=2).stdout
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        if "go2agent" in cmd and f"127.0.0.1:{self.port}" in cmd:
            try:
                os.killpg(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        self._clear_pid(pid)

    def _command(self) -> list[str] | None:
        if self._cmd is not None:
            return list(self._cmd) if not callable(self._cmd) else list(self._cmd(self.mode))
        return [self.python, "-u", "-m", "go2agent", "--hub", f"http://127.0.0.1:{self.port}"]

    async def _spawn(self, cmd: list[str]) -> None:
        code, self.code = self.code, None  # DimosProc would put it in GO2DIMOS_CODE; the agent reads GO2AGENT_CODE
        old = os.environ.get("GO2AGENT_CODE")
        try:
            if code:
                os.environ["GO2AGENT_CODE"] = code
            await super()._spawn(cmd)
        finally:
            self.code = code
            if old is None:
                os.environ.pop("GO2AGENT_CODE", None)
            else:
                os.environ["GO2AGENT_CODE"] = old
