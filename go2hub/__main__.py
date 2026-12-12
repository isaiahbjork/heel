"""Run the hub.

  .venv-cam/bin/python -m go2hub                      # real dog, read-only
  .venv-cam/bin/python -m go2hub --allow-motion       # real dog, motion on (operator + spotter)
  .venv-cam/bin/python -m go2hub --replay go2hub/captures/<file>.cap   # fake dog
  .venv-cam/bin/python -m go2hub --sim go2scan/sim/lot_crossing.json   # sim dog (moves, tests only)

The hub starts DimOS itself (go2hub/dimosproc.py): `--dimos dry` (default, Plan only), `drive` (needs the pairing
code), `off`. With a code DimOS always runs drive-capable; Plan/Drive is the hub's gate, switched instantly by the app
(`dimos_mode`, no restart). Control rules: docs/PROTOCOL.md "Control rules v2". Log: go2hub/captures/dimos.log.
`--agent on` also runs the Claude agent (go2agent, go2hub/agentproc.py; log go2hub/captures/agent.log).
`--watch on` (default when Watch is installed) runs Watch, the fixed-camera service (go2hub/watchproc.py; log
go2hub/captures/watch.log).
"""
import argparse
import asyncio
import logging
import os
from pathlib import Path
import signal

from aiohttp import web

from . import config
from .config import read_aes_key
from .link import RealLink, ReplayLink
from .server import Hub

log = logging.getLogger("go2hub")


async def amain(a) -> None:
    code = None
    if (a.allow_motion and not a.replay and not a.sim) or a.require_code:
        from .pairing import load_or_create

        code = load_or_create(new=a.new_code)
        print(f"\n  go2hub pairing code: {code}   (pilot hello must carry it; file ~/.go2hub_code)\n", flush=True)
    hub = Hub(mode="sim" if a.sim else "replay" if a.replay else "real", pair_code=code, brake=not a.no_brake,
              prior=not a.no_prior)
    if a.sim:
        from .simlink import SimLink

        link = SimLink(a.sim, hub)
    elif a.replay:
        link = ReplayLink(a.replay, hub, speed=a.speed, table=a.sport_table, move_via=a.move_via,
                          avoid={"on": True, "off": False}.get(a.replay_avoid))
    else:
        link = RealLink(a.dog, read_aes_key(), hub, allow_motion=a.allow_motion, table=a.sport_table,
                        min_soc=a.min_soc, move_via=a.move_via)
    hub.link = link
    runner = web.AppRunner(hub.app(), shutdown_timeout=1.0)
    await runner.setup()
    await web.TCPSite(runner, a.host, a.port).start()
    hub.start_loops()
    if a.dimos != "none":
        from .dimosproc import DimosProc

        hub.dimos_proc = DimosProc(a.port, mode=a.dimos, code=code)
        hub.dimos_proc.start()
    if a.agent == "on":
        from .agentproc import AgentProc

        hub.agent.proc = AgentProc(a.port, mode="on", code=code)
        hub.agent.proc.start()
    if a.watch == "on":
        from .watchproc import WatchProc

        hub.watch_proc = WatchProc(a.port, mode="on", hub_code=code)
        hub.watch_proc.start()
    advert = None
    if not a.no_bonjour and not a.sim:
        from .bonjour import Advert

        advert = Advert(a.port, a.dog, hub.mode)
        await advert.start()
    log.info("go2hub on http://%s:%d (%s, %s)", a.host, a.port, hub.mode,
                 "sim dog" if a.sim else "MOTION ENABLED" if a.allow_motion and not a.replay
                 else "read-only" if not a.replay else "fake dog")
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    link_task = asyncio.create_task(link.run_forever())
    done, _ = await asyncio.wait({link_task, asyncio.create_task(stop.wait())}, return_when=asyncio.FIRST_COMPLETED)
    if link_task in done and link_task.exception():
        log.error("link stopped: %s", link_task.exception())
    link_task.cancel()
    if hub.dimos_proc is not None:
        await hub.dimos_proc.close()  # before the link goes: DimOS is a client of this hub
    if hub.agent.proc is not None:
        await hub.agent.proc.close()
    if hub.watch_proc is not None:
        await hub.watch_proc.close()
    await link.disconnect()  # release the dog's one WebRTC slot
    if advert:
        await advert.stop()
    await hub.close_streams()
    await hub.stop_loops()
    await asyncio.to_thread(hub.memory.close)  # flush the frame index / coverage / places
    await runner.cleanup()
    log.info("go2hub stopped, dog link released")


def _last_dimos_mode() -> str:
    """The Plan only / Drive choice survives hub restarts (~/.go2hub_dimos_mode, written on every switch)."""
    try:
        m = config.mode_file().read_text().strip()
    except OSError:
        return "dry"
    return m if m in ("dry", "drive", "off") else "dry"


def main():
    p = argparse.ArgumentParser(prog="go2hub")
    p.add_argument("--robot-ip", "--dog", dest="dog", default=os.environ.get("GO2_IP"),
                   help="override; default finds the dog (unitree.lan, multicast, last good IP)")
    p.add_argument("--replay", metavar="CAPTURE")
    p.add_argument("--sim", metavar="WORLD_JSON", help="kinematic sim dog (tests only, never a real dog)")
    p.add_argument("--speed", type=float, default=1.0, help="replay speed")
    p.add_argument("--host", default=os.environ.get("GO2HUB_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.environ.get("GO2HUB_PORT", 8765)))
    p.add_argument("--allow-motion", action="store_true", help="send sport commands to the real dog")
    p.add_argument("--sport-table", choices=("normal", "mcf"), default=os.environ.get("GO2HUB_SPORT_TABLE", "normal"))
    p.add_argument("--min-soc", type=float, default=15, help="refuse to stay connected below this battery %%")
    p.add_argument("--no-bonjour", action="store_true")
    p.add_argument("--move-via", choices=("auto", "avoid", "sport", "joystick"), default=os.environ.get("GO2HUB_MOVE_VIA", "auto"),
                   help="auto = obstacles_avoid MOVE when the dog reports avoidance on, else sport Move")
    p.add_argument("--no-brake", action="store_true", help="turn off the hub's LiDAR brake")
    p.add_argument("--no-prior", action="store_true", help="do not send the aligned phone scan to the planner")
    p.add_argument("--replay-avoid", choices=("on", "off", "unknown"), default="unknown", help="fake avoid state")
    p.add_argument("--require-code", action="store_true", help="pairing code even without --allow-motion (e.g. replay)")
    p.add_argument("--new-code", action="store_true", help="rotate the pairing code")
    p.add_argument("--agent", choices=("on", "off"), default=os.environ.get("GO2HUB_AGENT", "off"),
                   help="run the Claude agent (go2agent; key in ~/.anthropic_api_key)")
    from .watchproc import default_mode as _watch_default
    p.add_argument("--watch", choices=("on", "off"), default=_watch_default(),
                   help="run Watch (fixed cameras, go2hub/watchproc.py); default on when it is installed")
    p.add_argument("--dimos", choices=("dry", "drive", "off", "none"), default=os.environ.get("GO2HUB_DIMOS") or _last_dimos_mode(),
                   help="DimOS planner the hub runs: dry = plans only (default), drive = sends moves (needs the "
                        "pairing code), off = not started (the app can start it), none = not managed at all")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    # The driver logs every data-channel message at INFO on the root logger; keep ours, quiet the rest.
    logging.getLogger().setLevel(logging.WARNING)
    for name in ("go2hub", "go2hub.link", "go2hub.discover", "go2hub.dimos", "go2hub.safety", "go2hub.agent",
                 "go2hub.cameras"):
        logging.getLogger(name).setLevel(logging.INFO)
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)
    asyncio.run(amain(a))


if __name__ == "__main__":
    main()
