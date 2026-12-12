"""Grab one front-camera frame from a stock Go2 over WebRTC (no DimOS needed).

Usage: go2_snapshot.py <robot-ip> <out.jpg>
Env: UNITREE_AES_128_KEY (only for Go2 firmware >= 1.1.15).
Close the Unitree app first: the dog accepts one WebRTC client at a time.
Venv: uv venv --python 3.12 .venv-cam && uv pip install unitree_webrtc_connect pillow
"""
import asyncio
import os
import sys

from unitree_webrtc_connect.webrtc_driver import UnitreeWebRTCConnection, WebRTCConnectionMethod


async def main(ip: str, out: str) -> None:
    conn = UnitreeWebRTCConnection(
        WebRTCConnectionMethod.LocalSTA, ip=ip, aes_128_key=os.environ.get("UNITREE_AES_128_KEY")
    )
    await conn.connect()
    conn.video.switchVideoChannel(True)
    # Read the receiver track directly: the driver hands the track to callbacks
    # during connect(), before any callback added here exists.
    track = next(t.receiver.track for t in conn.pc.getTransceivers() if t.kind == "video")

    async def grab():
        for _ in range(30):  # skip the first frames while the encoder settles
            frame = await track.recv()
        frame.to_image().save(out, quality=90)

    try:
        await asyncio.wait_for(grab(), 30)
        print(f"saved {out}")
    finally:
        await conn.disconnect()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2]))
