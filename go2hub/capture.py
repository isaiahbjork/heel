"""Read-only capture of the real dog: state topics, LiDAR voxels and video
(JPEG) for --seconds, into a capture file for --replay.

    .venv-cam/bin/python -m go2hub.capture --seconds 60

Sends no sport command. The only request is the motion-switcher CheckMode
query (api 1001, read-only; --no-probe skips it). Close the Unitree app first.
"""
import argparse
import asyncio
import json
import os
import time
from pathlib import Path

from . import capfile
from .config import read_aes_key
from .link import RealLink, find_rssi

MOTION_SWITCHER = "rt/api/motion_switcher/request"
# Read-only subscriptions to hunt for the dog's Wi-Fi RSSI (and anything else
# useful). --dump-first writes the first message of each to <capture>.first.json.
PROBE_TOPICS = ("rt/multiplestate", "rt/servicestate", "rt/selftest", "rt/lf/mainboardstate", "rt/lf/bmsstate",
                "rt/utlidar/lidar_state", "rt/uwbstate", "rt/sportmodestate", "rt/gptflowfeedback")
CHECK_MODE = 1001  # unitree_sdk2 MotionSwitcherClient::CheckMode (read-only)


class Recorder:
    def __init__(self, w: capfile.Writer):
        self.w = w
        self.first = {}

    def on_topic(self, ts, topic, data):
        self.w.topic(ts, topic, data)
        self.first.setdefault(topic, data)

    def on_lidar(self, ts, meta, raw):
        self.w.lidar(ts, meta, raw)
        self.first.setdefault("lidar_meta", meta)

    def on_video(self, ts, jpeg):
        self.w.video(ts, jpeg)

    def on_link(self, up):
        self.w.note(time.time(), {"link": up})


async def main(a) -> None:
    out = Path(a.out or Path(__file__).parent / "captures" / time.strftime("go2-%Y%m%d-%H%M%S.cap"))
    out.parent.mkdir(parents=True, exist_ok=True)
    w = capfile.Writer(out)
    rec = Recorder(w)
    link = RealLink(a.ip, read_aes_key(), rec, allow_motion=False, jpeg_fps=a.fps, min_soc=a.min_soc,
                    extra_topics=() if a.no_probe else PROBE_TOPICS)
    t0 = time.time()
    try:
        await link.connect()
        print(f"connected; battery {link.soc}%")
        if not a.no_probe:
            try:
                ans = await link.request(MOTION_SWITCHER, CHECK_MODE)
                w.note(time.time(), {"probe": "motion_switcher.CheckMode", "answer": ans})
                print("CheckMode:", json.dumps(ans.get("data", ans))[:400])
            except Exception as e:
                print("CheckMode failed:", type(e).__name__, e)
        w.note(time.time(), {"probe": "obstacles_avoid.SWITCH_GET", "avoid": link.avoid,
                             "answer": getattr(link, "avoid_answer", None)})
        print("obstacle avoidance:", link.avoid)
        st = link.stats
        w.note(time.time(), {"network_status": st.network})
        print("network status:", st.network)
        await asyncio.sleep(a.seconds)
    finally:
        await link.disconnect()
        w.close()
    dt = time.time() - t0
    print("dog_link at end:", link.link_stats(), "network:", link.stats.network)
    print("topics seen:", sorted(t for t in rec.first if t.startswith("rt/")))
    hits = {t: find_rssi(d) for t, d in rec.first.items()}
    print("rssi-like fields:", {t: v for t, v in hits.items() if v is not None} or "none")
    print(f"disconnected; {dt:.1f} s, frames in {link.frames_in} ({link.frames_in / dt:.1f}/s decoded)")
    print("records:", {k: v for k, v in zip(("topic", "lidar", "video", "note"), w.counts.values())})
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB)")
    if a.dump_first:
        Path(str(out) + ".first.json").write_text(json.dumps(rec.first, indent=1, default=str)[:200000])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--robot-ip", "--ip", dest="ip", default=os.environ.get("GO2_IP"), help="override; default discovers")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--fps", type=float, default=15, help="JPEG rate stored")
    p.add_argument("--out")
    p.add_argument("--min-soc", type=float, default=15)
    p.add_argument("--no-probe", action="store_true")
    p.add_argument("--dump-first", action="store_true", help="also write the first message per topic as JSON")
    asyncio.run(main(p.parse_args()))
