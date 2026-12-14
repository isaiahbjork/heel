"""Rider phone (PROTOCOL.md "Rider phone (v1)"): frames over the WS become a camera, mic transcripts, speaker, fenced."""
import asyncio
import json

import cv2
import numpy as np

from go2hub.tests.test_watch_role import rig, until


def _jpg():
    return cv2.imencode(".jpg", np.zeros((72, 128, 3), np.uint8))[1].tobytes()


def test_rider_frames_heard_say():
    async def go():
        hub, srv, sess, connect = await rig()
        try:
            pilot = await connect("pilot", "iPhone")
            rider = await connect("rider", "Back Phone")
            assert rider.of("hello_ack")[0]["role"] == "rider"
            await rider.send(t="rider_hello", name="Back Phone", lenses=["wide", "ultrawide"])
            assert await until(lambda: len(rider.of("rider_ack")) == 2)
            assert set(rider.of("rider_ack")[-1]["cameras"]) == {"rider-back-phone-wide", "rider-back-phone-ultrawide"}
            hdr = bytes([4]) + b"wide"
            for _ in range(4):
                await rider.ws.send_bytes(hdr + _jpg())
                await asyncio.sleep(0.05)
            cam = hub.cameras.cams["rider-back-phone-wide"]
            assert await until(lambda: cam.jpg is not None)
            async with sess.get(srv.make_url("/cameras")) as r:
                info = {c["id"]: c for c in (await r.json())["cameras"]}
            assert info["rider-back-phone-wide"]["live"] and info["rider-back-phone-wide"]["kind"] == "phone"
            async with sess.get(srv.make_url("/cameras/rider-back-phone-wide/snapshot.jpg")) as r:
                assert r.status == 200 and (await r.read())[:2] == b"\xff\xd8"
            # mic
            await rider.send(t="rider_heard", text="hello dog", final=True)
            assert await until(lambda: pilot.of("rider_heard"))
            async with sess.get(srv.make_url("/rider/heard?since_s=60")) as r:
                assert (await r.json())["heard"][0]["text"] == "hello dog"
            # speaker: agent path (HTTP) and pilot path (WS)
            async with sess.post(srv.make_url("/rider/say"), json={"text": "Hi there"}) as r:
                assert (await r.json())["riders"] == 1
            assert await until(lambda: rider.of("rider_say"))
            await pilot.send(t="rider_say", text="Second")
            assert await until(lambda: len(rider.of("rider_say")) == 2)
            # fenced: a rider never drives
            await rider.send(t="take_control")
            await rider.send(t="move", vx=0.5, vy=0, wz=0)
            await asyncio.sleep(0.1)
            assert hub.safety.controller is None
            # disconnect drops its cameras
            await rider.ws.close()
            assert await until(lambda: "rider-back-phone-wide" not in hub.cameras.cams)
            async with sess.post(srv.make_url("/rider/say"), json={"text": "x"}) as r:
                assert (await r.json())["error"] == "no rider phone"
        finally:
            await sess.close()
            await srv.close()
    asyncio.run(go())


def _h264_aus(n=10, w=320, h=240):
    import fractions

    import av
    c = av.CodecContext.create("libx264", "w")
    c.width, c.height, c.pix_fmt, c.time_base = w, h, "yuv420p", fractions.Fraction(1, 15)
    c.options = {"tune": "zerolatency", "bframes": "0"}
    c.open()
    out = []
    for i in range(n):
        f = av.VideoFrame.from_ndarray(np.full((h, w, 3), 20 * i, np.uint8), format="bgr24").reformat(format="yuv420p")
        f.pts = i
        out += [bytes(p) for p in c.encode(f)]
    out += [bytes(p) for p in c.encode(None)]
    return out


def test_rider_h264_photo_stream():
    async def go():
        hub, srv, sess, connect = await rig()
        try:
            pilot = await connect("pilot", "iPhone")
            rider = await connect("rider", "Back")
            assert await until(lambda: rider.of("rider_ack"))
            for au in _h264_aus():
                await rider.ws.send_bytes(bytes([4]) + b"wide" + au)
                await asyncio.sleep(0.03)
            cam = hub.cameras.cams["rider-back-wide"]
            assert await until(lambda: cam.seq >= 5)
            assert cam.jpg[:2] == b"\xff\xd8"
            # stream size: agent HTTP and pilot WS
            async with sess.post(srv.make_url("/rider/stream"), json={"resolution": "4k"}) as r:
                assert (await r.json())["riders"] == 1
            assert await until(lambda: rider.of("rider_stream"))
            assert rider.of("rider_stream")[-1]["resolution"] == "4k"
            async with sess.post(srv.make_url("/rider/stream"), json={"resolution": "8k"}) as r:
                assert r.status == 400

            # photo: the phone answers rider_photo with a p:<req> binary + rider_photo_result
            async def phone():
                assert await until(lambda: rider.of("rider_photo"))
                q = rider.of("rider_photo")[-1]
                tag = ("p:" + q["req"]).encode()
                await rider.ws.send_bytes(bytes([len(tag)]) + tag + _jpg())
                await rider.send(t="rider_photo_result", req=q["req"], ok=True, w=128, h=72, lens="wide")
            ph = asyncio.create_task(phone())
            async with sess.post(srv.make_url("/rider/photo"), json={"lens": "wide"}) as r:
                d = await r.json()
            await ph
            assert d["ok"] and d["w"] == 128, d
            async with sess.get(srv.make_url(d["url"])) as r:
                assert r.status == 200 and (await r.read())[:2] == b"\xff\xd8"
        finally:
            await sess.close()
            await srv.close()
    asyncio.run(go())


def test_dog_audio_listen_and_talk():
    async def go():
        hub, srv, sess, connect = await rig()
        try:
            pilot = await connect("pilot", "iPhone")
            pilot2 = await connect("pilot", "Mac")
            rider = await connect("rider", "Back")
            assert await until(lambda: rider.of("rider_ack"))
            await rider.send(t="audio_register", source={"rate": 16000, "format": "pcm16"},
                             sink={"rate": 16000, "format": "pcm16"})
            assert await until(lambda: rider.of("audio_register_ack"))
            st = hub.state_msg()
            assert st["audio_sources"][0]["id"] == "rider-back-mic" and st["audio_sinks"][0]["id"] == "rider-back-speaker"
            # listen: first listener turns the mic on, audio flows, leaving turns it off
            r = await sess.get(srv.make_url("/audio/listen"))
            assert r.status == 200
            assert await until(lambda: any(m.get("on") for m in rider.of("audio_in_ctl")))
            pcm = b"\x01\x00" * 640
            for _ in range(3):
                await rider.ws.send_bytes(bytes([2]) + b"ai" + pcm)
            got = await asyncio.wait_for(r.content.readexactly(len(pcm) * 3), 3)
            assert got == pcm * 3
            r.close()
            assert await until(lambda: rider.of("audio_in_ctl")[-1]["on"] is False)
            # talk: one pilot at a time, the rider gets audio_out_ctl, then the audio
            await pilot.send(t="audio_talk", on=True)
            assert await until(lambda: pilot.of("audio_talk_result"))
            assert pilot.of("audio_talk_result")[-1]["ok"]
            assert await until(lambda: rider.of("audio_out_ctl"))
            await pilot2.send(t="audio_talk", on=True)
            assert await until(lambda: pilot2.of("audio_talk_result"))
            assert not pilot2.of("audio_talk_result")[-1]["ok"]
            sent = []
            orig = hub.audio._send_bin
            hub.audio._send_bin = lambda cid, d: (sent.append(d), orig(cid, d))
            await pilot.ws.send_bytes(bytes([2]) + b"ao" + pcm)
            await pilot2.ws.send_bytes(bytes([2]) + b"ao" + pcm)  # not the talker: dropped
            assert await until(lambda: len(sent) == 1)
            await asyncio.sleep(0.1)
            assert len(sent) == 1 and sent[0] == bytes([2]) + b"ao" + pcm
            await pilot.send(t="audio_talk", on=False)
            assert await until(lambda: rider.of("audio_out_ctl")[-1]["on"] is False)
            # a viewer may not talk
            viewer = await connect("viewer", "x")
            await viewer.send(t="audio_talk", on=True)
            assert await until(lambda: viewer.of("audio_talk_result"))
            assert not viewer.of("audio_talk_result")[-1]["ok"]
            await rider.ws.close()
            assert await until(lambda: not hub.audio.sources and not hub.audio.sinks)
        finally:
            await sess.close()
            await srv.close()
    asyncio.run(go())


def test_rider_back_front_rotation_lens():
    async def go():
        hub, srv, sess, connect = await rig()
        try:
            pilot = await connect("pilot", "iPhone")
            rider = await connect("rider", "Back")
            await rider.send(t="rider_hello", name="Dog", cams=["back", "front"], lens="ultrawide", rotation=90)
            assert await until(lambda: any(set(a.get("cameras", [])) == {"rider-dog-back", "rider-dog-front"}
                                           for a in rider.of("rider_ack")))
            info = {c["id"]: c for c in hub.cameras.summary()}
            assert info["rider-dog-back"]["meta"]["lens"] == "ultrawide" and info["rider-dog-back"]["meta"]["rotation"] == 90
            assert info["rider-dog-front"]["meta"]["facing"] == "backward"
            await rider.ws.send_bytes(bytes([5]) + b"front" + _jpg())
            assert await until(lambda: hub.cameras.cams["rider-dog-front"].jpg is not None)
            # lens: agent HTTP and pilot WS reach the phone; the phone's re-declare updates the camera live
            async with sess.post(srv.make_url("/rider/lens"), json={"lens": "tele"}) as r:
                assert (await r.json())["riders"] == 1
            await pilot.send(t="rider_lens", lens="wide")
            assert await until(lambda: [m["lens"] for m in rider.of("rider_lens")] == ["tele", "wide"])
            assert pilot.of("rider_lens_result") or await until(lambda: pilot.of("rider_lens_result"))
            await rider.send(t="rider_hello", name="Dog", cams=["back", "front"], lens="wide", rotation=0)
            assert await until(lambda: hub.cameras.cams["rider-dog-back"].info()["meta"]["lens"] == "wide")
            assert hub.cameras.cams["rider-dog-back"].info()["name"] == "Dog back (wide)"
            assert hub.rider.summary()[0]["rotation"] == 0
            async with sess.post(srv.make_url("/rider/lens"), json={"lens": "zoom"}) as r:
                assert r.status == 400
        finally:
            await sess.close()
            await srv.close()
    asyncio.run(go())


def test_rider_zoom():
    async def go():
        hub, srv, sess, connect = await rig()
        try:
            pilot = await connect("pilot", "iPhone")
            rider = await connect("rider", "Back")
            await rider.send(t="rider_hello", name="Dog", cams=["back"], lens="wide", rotation=90)
            assert await until(lambda: "rider-dog-back" in hub.cameras.cams)
            async with sess.post(srv.make_url("/rider/zoom"), json={"factor": 2.5, "x": 0.3, "y": 0.6}) as r:
                assert (await r.json())["riders"] == 1
            await pilot.send(t="rider_zoom", factor=0.5)
            assert await until(lambda: len(rider.of("rider_zoom")) == 2)
            z = rider.of("rider_zoom")
            assert z[0] == {"t": "rider_zoom", "factor": 2.5, "x": 0.3, "y": 0.6} and z[1]["factor"] == 0.5
            async with sess.post(srv.make_url("/rider/zoom"), json={"factor": 50}) as r:
                assert r.status == 400
            crop = {"x": 0.3, "y": 0.3, "w": 0.4, "h": 0.4}
            await rider.send(t="rider_status", zoom=2.5, crop=crop)
            assert await until(lambda: hub.cameras.cams["rider-dog-back"].info()["meta"].get("zoom") == 2.5)
            assert hub.cameras.cams["rider-dog-back"].info()["meta"]["crop"] == crop
        finally:
            await sess.close()
            await srv.close()
    asyncio.run(go())


def test_rider_h264_passthrough():
    async def go():
        hub, srv, sess, connect = await rig()
        try:
            rider = await connect("rider", "Back")
            await rider.send(t="rider_hello", name="Dog", cams=["back"], lens="wide", rotation=0)
            assert await until(lambda: "rider-dog-back" in hub.cameras.cams)
            ws = await sess.ws_connect(srv.make_url("/cameras/rider-dog-back/h264"))
            assert await until(lambda: rider.of("rider_keyframe"))  # a new viewer asks the phone for a keyframe
            aus = _h264_aus(12)
            for au in aus[3:] + aus[:3]:  # starts mid-GOP: the client must still start at a keyframe
                await rider.ws.send_bytes(bytes([4]) + b"back" + au)
                await asyncio.sleep(0.01)
            got = []
            try:
                while True:
                    m = await asyncio.wait_for(ws.receive(), 1.0)
                    got.append(m.data)
            except asyncio.TimeoutError:
                pass
            assert got and got[0] == aus[0], "first access unit = the keyframe, bytes unchanged"
            assert got == aus[:3][:len(got)]
            await ws.close()
            assert await until(lambda: not hub.rider.subs)
        finally:
            await sess.close()
            await srv.close()
    asyncio.run(go())


def test_rider_torch_and_dog_light():
    async def go():
        hub, srv, sess, connect = await rig()
        try:
            pilot = await connect("pilot", "iPhone")
            rider = await connect("rider", "Back")
            await rider.send(t="rider_hello", name="Dog", cams=["back"], lens="wide", rotation=0)
            assert await until(lambda: "rider-dog-back" in hub.cameras.cams)
            async with sess.post(srv.make_url("/rider/torch"), json={"on": True, "level": 0.5}) as r:
                assert (await r.json())["riders"] == 1
            await pilot.send(t="rider_torch", on=False)
            assert await until(lambda: len(rider.of("rider_torch")) == 2)
            assert rider.of("rider_torch")[0] == {"t": "rider_torch", "on": True, "level": 0.5}
            assert rider.of("rider_torch")[1] == {"t": "rider_torch", "on": False}
            async with sess.post(srv.make_url("/rider/torch"), json={"on": "yes"}) as r:
                assert r.status == 400
            await rider.send(t="rider_status", torch={"on": True, "level": 0.5}, zoom=1)
            assert await until(lambda: hub.cameras.cams["rider-dog-back"].info()["meta"].get("torch") == {"on": True, "level": 0.5})
            async with sess.post(srv.make_url("/dog/light"), json={"level": 11}) as r:
                assert (await r.json())["ok"] is False
            await pilot.send(t="dog_light", level=5)  # sim hub: no real dog link to light
            assert await until(lambda: pilot.of("dog_light_result"))
            assert pilot.of("dog_light_result")[0]["level"] == 5
        finally:
            await sess.close()
            await srv.close()
    asyncio.run(go())
