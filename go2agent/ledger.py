"""The search agent's list of things standing at walls, kept by the harness (12-18).

wallobj.find() sees them in the hub's local obstacle grid (last 60 s of LiDAR around the dog: no odometry drift in
it). This ledger remembers them in odom, which photos were taken down the wall line at each end, and which one the
dog is busy with. Nothing here depends on the agent's own notes: on 12-18 the agent stopped writing notes because
"noting objects at walls seems to trigger required line-ups".

States: pending -> judging (every open end has its line shot; the photo judge looks) -> done; or blocked (the
judge accepted the agent's reason); or unfinished (released without the views: listed in the report).
"""
from __future__ import annotations

import math

from . import wallobj

MERGE_M = 0.7  # a find this close to a known object is the same object
PHOTO_ENGAGE_M = 3.0  # a deliberate photo with the object in view from within this = the dog is working on it
STOP_ENGAGE_M = 2.0  # so is ending a drive this close to it
NEAR_M = 4.5


def side(deg: float) -> str:
    return ("east", "north-east", "north", "north-west", "west", "south-west", "south",
            "south-east")[round((deg % 360) / 45) % 8]


class Ledger:
    def __init__(self):
        self.objs: list[dict] = []
        self._id = 0

    # ---- finds ------------------------------------------------------------------------------------------------
    def merge(self, found: list[dict], now: float) -> list[dict]:
        """Add / refresh objects from one wallobj.find(). -> the new ones."""
        new = []
        for f in found:
            # a long thing (a bush) seen from one end has its centre elsewhere than seen from the other
            o = min((q for q in self.objs if math.hypot(q["x"] - f["x"], q["y"] - f["y"])
                     <= max(MERGE_M, 0.5 * max(q.get("len", 0.0), f["len"]) + 0.3)),
                    key=lambda q: math.hypot(q["x"] - f["x"], q["y"] - f["y"]), default=None)
            if o is None:
                self._id += 1
                o = {"id": self._id, "status": "pending", "engaged": None, "t0": now, "photos": [], "judged": 0,
                     "need": None, "name": None, "refused": 0, "ends": []}
                self.objs.append(o)
                new.append(o)
            elif o["status"] != "pending":
                continue  # finished things keep the geometry they were finished with
            old = o["ends"]
            ends = []
            for e in f["ends"]:
                e = {**e, "shot": None}
                for q in old:
                    if q.get("shot") is not None and q["ex"] * e["ex"] + q["ey"] * e["ey"] > 0.7:
                        e.update(shot=q["shot"], closed=False)  # a shot was taken from there: it was open
                ends.append(e)
            # an end seen open once stays open while the object is seen from the other side (occluded = unknown)
            for q in old:
                if not q["closed"] and not any(q["ex"] * e["ex"] + q["ey"] * e["ey"] > 0.7 for e in ends):
                    ends.append(q)
            o.update(x=f["x"], y=f["y"], len=f["len"], gap=f["gap"], corner=f["corner"], ends=ends)
        return new

    def match(self, x: float, y: float, r: float) -> dict | None:
        best, bd = None, r
        for o in self.objs:
            d = math.hypot(o["x"] - x, o["y"] - y)
            if d <= bd:
                best, bd = o, d
        return best

    @staticmethod
    def label(o: dict) -> str:
        return o["name"] or f"thing at a wall #{o['id']} ({o['x']:.1f}, {o['y']:.1f})"

    # ---- photos -----------------------------------------------------------------------------------------------
    @staticmethod
    def open_ends(o: dict) -> list[dict]:
        return [e for e in o["ends"] if not e["closed"]]

    @classmethod
    def missing(cls, o: dict) -> list[dict]:
        return [e for e in cls.open_ends(o) if e.get("shot") is None]

    @classmethod
    def line_up(cls, o: dict) -> list[dict]:
        """What is left to do at o, for the agent: where to put the lens and which way to face."""
        return [{"from_end": side(math.degrees(math.atan2(e["ey"], e["ex"]))), "go_to": list(e["spot"]),
                 "face_yaw_deg": e["yaw"]} for e in cls.missing(o)]

    def on_photo(self, sx: float, sy: float, syaw: float, fid, lens: str | None, now: float) -> dict:
        """A deliberate photo, lens at (sx, sy) looking syaw. Marks line shots, engages objects in view.
        -> {"hits": [(o, end)], "completed": [o], "near": o | None, "why": str | None}: near = the closest pending
        object in view; why = why this photo was no line shot for it (None when it was, or nothing is near)."""
        half = math.radians(53 if lens == "ultrawide" else 36)
        hits, completed, near, near_d = [], [], None, 1e9
        for o in self.objs:
            if o["status"] != "pending":
                continue
            d = math.hypot(o["x"] - sx, o["y"] - sy)
            if d > NEAR_M:
                continue
            off = abs(math.remainder(math.atan2(o["y"] - sy, o["x"] - sx) - syaw, math.tau))
            in_view = d <= 0.7 or off <= half
            got = False
            for e in self.missing(o):
                if wallobj.shot_hits(e, sx, sy, syaw) and not self._hidden(o, e, sx, sy):
                    e["shot"] = fid
                    hits.append((o, e))
                    got = True
            if in_view and d <= PHOTO_ENGAGE_M or got:
                if o["engaged"] is None:
                    o["engaged"] = now
                if fid is not None and fid not in o["photos"]:
                    o["photos"].append(fid)
                    del o["photos"][:-12]
                if d < near_d:
                    near, near_d = o, d
            if got and self.open_ends(o) and not self.missing(o):
                completed.append(o)
            elif in_view and d <= PHOTO_ENGAGE_M and not self.open_ends(o) and not o["need"]:
                completed.append(o)  # no end is open by the LiDAR: the judge decides on the photos there are
        why = None
        if near is not None and not any(o is near for o, _e in hits) and self.missing(near):
            why = self._why_not(near, sx, sy, syaw)
        return {"hits": hits, "completed": completed, "near": near, "why": why}

    def _hidden(self, o: dict, e: dict, sx: float, sy: float) -> bool:
        """Does another thing at the same wall stand between the lens and o's end (o is then not seen)?"""
        along = (sx - e["ax"]) * e["ex"] + (sy - e["ay"]) * e["ey"]
        for q in self.objs:
            if q is o:
                continue
            a = (q["x"] - e["ax"]) * e["ex"] + (q["y"] - e["ay"]) * e["ey"]
            perp = (q["x"] - e["wx"]) * e["nx"] + (q["y"] - e["wy"]) * e["ny"]
            if 0.2 < a < along - 0.2 and -0.2 < perp < 1.0:
                return True
        return False

    @classmethod
    def _why_not(cls, o: dict, sx: float, sy: float, syaw: float) -> str:
        best, txt = -2.0, ""
        for e in cls.missing(o):
            perp = (sx - e["wx"]) * e["nx"] + (sy - e["wy"]) * e["ny"]
            along = (sx - e["ax"]) * e["ex"] + (sy - e["ay"]) * e["ey"]
            facing = math.cos(syaw) * -e["ex"] + math.sin(syaw) * -e["ey"]
            if facing <= best:
                continue
            best = facing
            bits = []
            if perp > wallobj.LINE_PERP_MAX_M:
                bits.append(f"the lens was {perp:.1f} m off the wall (a line shot needs it within "
                            f"{wallobj.LINE_PERP_MAX_M} m: slide sideways to the wall until the brake stops you)")
            elif perp <= 0:
                bits.append("the lens was on the wrong side of the wall line")
            if facing < math.cos(math.radians(wallobj.LINE_FACE_DEG)):
                off = math.degrees(math.acos(max(-1.0, min(1.0, facing))))
                bits.append(f"it looked {off:.0f} deg away from the wall's direction (face yaw_deg={e['yaw']})")
            if along < -0.2:
                bits.append("the lens was past the object's end, not before it (back up along the wall)")
            elif along > wallobj.LINE_ALONG_MAX_M:
                bits.append(f"the lens was {along:.1f} m from the object's end (get within 1-2 m)")
            txt = "; ".join(bits) or "it was close but not along the wall"
        return txt

    def on_stop(self, x: float, y: float, now: float) -> list[dict]:
        out = []
        for o in self.objs:
            if o["status"] == "pending" and math.hypot(o["x"] - x, o["y"] - y) <= STOP_ENGAGE_M:
                if o["engaged"] is None:
                    o["engaged"] = now
                out.append(o)
        return out

    # ---- what holds the dog -----------------------------------------------------------------------------------
    def pending(self, x: float, y: float) -> list[dict]:
        return sorted((o for o in self.objs if o["status"] == "pending"),
                      key=lambda o: math.hypot(o["x"] - x, o["y"] - y))

    def current(self, x: float, y: float) -> dict | None:
        """The object the dog is busy with: the nearest engaged pending one."""
        for o in self.pending(x, y):
            if o["engaged"] is not None:
                return o
        return None

    def counts(self) -> dict:
        c: dict = {}
        for o in self.objs:
            c[o["status"]] = c.get(o["status"], 0) + 1
        return c
