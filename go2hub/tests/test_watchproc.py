"""The hub supervises Watch (go2hub/watchproc.py): start, restart on crash, stop on close; not installed = quiet."""
import asyncio
import sys

from go2hub import watchproc
from go2hub.server import Hub
from go2hub.watchproc import WatchProc


def test_not_installed_is_quiet(tmp_path, monkeypatch):
    monkeypatch.setenv("GO2HUB_WATCH_DIR", str(tmp_path / "nope"))
    monkeypatch.delenv("GO2HUB_WATCH_CMD", raising=False)
    monkeypatch.delenv("GO2HUB_WATCH", raising=False)
    assert watchproc.find_watch() is None and watchproc.default_mode() == "off"
    hub = Hub(mode="sim", brake=False)
    assert hub.state_msg()["watch"] is None and hub.health()["watch"] is None

    async def go():
        w = WatchProc(8766, log_path=tmp_path / "w.log", pid_path=tmp_path / "w.pid")
        w.start()
        await asyncio.sleep(0.2)
        assert w.state == "failed" and "not installed" in w.last_error and w.proc is None
        await w.close()
    asyncio.run(go())


def test_found_when_installed(tmp_path, monkeypatch):
    (tmp_path / "watch").mkdir()
    (tmp_path / "watch" / "__main__.py").write_text("")
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / ".venv" / "bin" / "python").write_text("")
    monkeypatch.setenv("GO2HUB_WATCH_DIR", str(tmp_path))
    monkeypatch.delenv("GO2HUB_WATCH", raising=False)
    assert watchproc.default_mode() == "on"
    w = WatchProc(8766)
    cmd = w._command()
    assert cmd[cmd.index("--hub"):cmd.index("--hub") + 4] == ["--hub", "http://127.0.0.1:8766", "--port", "8790"]
    assert cmd[-2:] == ["--hub-dispatch", "ws://127.0.0.1:8766/ws"]  # dispatch on by default (GO2HUB_WATCH_DISPATCH=off turns it off)
    monkeypatch.setenv("GO2HUB_WATCH", "off")
    assert watchproc.default_mode() == "off"


def test_supervise_restart_and_stop(tmp_path, monkeypatch):
    # a stand-in that dies after 0.3 s the first time (a marker file), then stays up
    marker = tmp_path / "ran"
    script = tmp_path / "fake_watch.py"
    script.write_text(f"import os, time, pathlib\nm = pathlib.Path({str(marker)!r})\n"
                      "first = not m.exists()\nm.write_text('x')\ntime.sleep(0.3 if first else 60)\n"
                      "raise SystemExit(3)\n")
    monkeypatch.setenv("GO2HUB_WATCH_CMD", f"{sys.executable} {script} {{port}} {{watch_port}}")

    async def go():
        hub = Hub(mode="sim", brake=False)
        w = WatchProc(8791, log_path=tmp_path / "w.log", pid_path=tmp_path / "w.pid", backoff=(0.2, 0.4))
        hub.watch_proc = w
        assert w.watch_port == 8815
        w.start()
        for _ in range(50):
            await asyncio.sleep(0.1)
            if w.restarts >= 1 and w.state == "running":
                break
        assert w.restarts >= 1 and w.state == "running" and w.last_exit == 3
        s = hub.state_msg()["watch"]
        assert s["running"] and s["cameras"] == 0 and s["url"] == "http://127.0.0.1:8815/"
        pid = w.proc.pid
        await w.close()
        assert w.proc is None or w.proc.returncode is not None
        import os
        try:
            os.kill(pid, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        assert not alive
        assert "go2hub starts Watch" in (tmp_path / "w.log").read_text()
    asyncio.run(go())
