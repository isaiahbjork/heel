"""Client tools Claude gets (PROTOCOL.md "Memory + agent": exactly these names). Schemas here; implementations in agent.py.

look_around: the HUB turns the dog (`{"t":"agent_turn", dyaw}`), not the agent: free control only, normal
Move/lease/caps/brake, refused in Plan only mode. The agent never sends `move`.
go_to: a goal through the hub's one goal path (Drive -> DimOS drives; Plan only -> DimOS plans, the dog stays).
"""

XY = {"type": "number", "description": "metres, odom frame (the frame of map_image)"}

TOOLS = [
    {
        "name": "map_image",
        "description": "Top-down map PNG of what the dog knows: LiDAR floor (white), unknown (grey), obstacles "
                       "(black), camera coverage (green tint), tagged places, memory hits, viewpoints, the dog "
                       "(red arrow). Odom frame, metre grid labelled on every edge. Use it to pick viewpoints.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "camera_frames",
        "description": "The latest n camera frames (front camera, ~70 deg wide, shown at 1024x576), ~0.4 s apart, with "
                       "the dog pose for each, center_range_m (LiDAR distance along the image centre column) and the "
                       "local detector's hits for the current target.",
        "input_schema": {"type": "object", "properties": {
            "n": {"type": "integer", "minimum": 1, "maximum": 4, "description": "frames, default 1"}},
            "additionalProperties": False},
    },
    {
        "name": "look_around",
        "description": "The dog turns in place in 5 steps of 72 deg and returns one camera frame per heading "
                       "(with the local detector run on each). Stops early on a detector hit. Plan only mode: "
                       "no turning, one frame.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "go_to",
        "description": "Send a navigation goal (DimOS plans and drives) and wait until it arrives or fails. While "
                       "driving, the local detector checks every frame for the search target; a hit pauses the "
                       "drive and returns the frame for you to confirm. stop_m > 0 stops that far short of (x, y) "
                       "(use 1.0 to approach a found object). Plan only mode: the path is planned and shown, the "
                       "dog does not move. Each go_to with stop_m 0 uses one viewpoint of the budget.",
        "input_schema": {"type": "object", "properties": {
            "x": XY, "y": XY,
            "stop_m": {"type": "number", "minimum": 0, "maximum": 3, "description": "stop this far short, default 0"},
            "plan": {"type": "array", "maxItems": 10, "description": "optional: the remaining viewpoints you plan "
                     "after this one, best first (shown in the app)",
                     "items": {"type": "object", "properties": {"x": XY, "y": XY}, "required": ["x", "y"]}}},
            "required": ["x", "y"], "additionalProperties": False},
    },
    {
        "name": "memory_search",
        "description": "Search the dog's camera memory (frames stored while it moved) by text. Returns the best "
                       "matching frames with the pose they were taken from, top ones as images.",
        "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"],
                         "additionalProperties": False},
    },
    {
        "name": "tag_place",
        "description": "Save the dog's current pose as a named place.",
        "input_schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"],
                         "additionalProperties": False},
    },
    {
        "name": "places",
        "description": "Tagged places: name, x, y, yaw (odom).",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "detect",
        "description": "Run the local fast detector on the latest frame and make `text` the search target for "
                       "the drive-time detector. Works for simple colours (\"orange ball\", \"red box\"); for "
                       "anything else it says so: then use camera_frames and look yourself.",
        "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"],
                         "additionalProperties": False},
    },
    {
        "name": "stop",
        "description": "Cancel the current navigation goal; the dog stops and stands.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "camera_zoom",
        "description": "Digital zoom (the Go2 camera has no optical zoom, UNVERIFIED): crop a region of a camera "
                       "frame at full resolution (1280x720) and get it upscaled to 1024 px. x, y, w, h = the region in "
                       "pixels of the frame as you saw it (1024x576 for live frames). frame: a frame id you were "
                       "shown; omit for a new live frame. Use it to check small or far things before claiming them. "
                       "The zoom frame can be cited in locate / report (px in the zoom image).",
        "input_schema": {"type": "object", "properties": {
            "x": {"type": "number"}, "y": {"type": "number"}, "w": {"type": "number"}, "h": {"type": "number"},
            "frame": {"type": "integer"}}, "required": ["x", "y", "w", "h"], "additionalProperties": False},
    },
    {
        "name": "pose",
        "description": "Body pose for a better view: stand, sit or lie_down (lower camera, e.g. to look under "
                       "furniture). The dog holds it (you keep control) until you stand or drive; go_to and "
                       "look_around stand it up first. Refused in plan only mode; Stop ends it.",
        "input_schema": {"type": "object", "properties": {
            "name": {"type": "string", "enum": ["stand", "sit", "lie_down"]}}, "required": ["name"],
            "additionalProperties": False},
    },
    {
        "name": "tilt",
        "description": "Pitch the body while standing, -20..20 deg (positive = nose down, UNVERIFIED sign), e.g. to "
                       "look at the floor right in front. 0 = level. Held until tilt 0, stand, go_to or look_around. "
                       "locate assumes a level camera: measure positions at tilt 0. Refused in plan only mode.",
        "input_schema": {"type": "object", "properties": {
            "pitch_deg": {"type": "number", "minimum": -20, "maximum": 20}}, "required": ["pitch_deg"],
            "additionalProperties": False},
    },
    {
        "name": "locate",
        "description": "Measure where an object you see in a camera frame is. Give the frame id (from the frame's "
                       "label) and px = [u, v], the object's pixel in that frame: the bottom centre where it meets the "
                       "floor (else its centre). The bearing is cast from the pose the frame was taken from against "
                       "the LiDAR map (first obstacle), or the camera ground plane for low objects the LiDAR misses. "
                       "Returns odom x, y, the method, and the distance from the dog NOW. Use these numbers; never "
                       "estimate distances yourself.",
        "input_schema": {"type": "object", "properties": {
            "frame": {"type": "integer", "description": "frame id of a camera frame you were shown"},
            "px": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
                   "description": "[u, v] pixel: u from the left, v from the top, in that frame's size"}},
            "required": ["frame", "px"], "additionalProperties": False},
    },
    {
        "name": "nudge",
        "description": "Small move without a DimOS goal, slow (0.2 m/s), under the hub brake: first forward_m "
                       "(negative = back up) and left_m (negative = right), at most 0.4 m together, then turn_deg "
                       "(+ = left, at most 90). For when the dog is too close to something to turn, or a goal "
                       "overshot: e.g. nudge(forward_m=-0.3) then nudge(turn_deg=90). The brake still stops it near "
                       "obstacles (result says how far it really moved). Refused in plan only mode; Stop or a stick "
                       "touch aborts it.",
        "input_schema": {"type": "object", "properties": {
            "forward_m": {"type": "number", "minimum": -0.4, "maximum": 0.4},
            "left_m": {"type": "number", "minimum": -0.4, "maximum": 0.4},
            "turn_deg": {"type": "number", "minimum": -90, "maximum": 90}}, "additionalProperties": False},
    },
    {
        "name": "clearance",
        "description": "Distances around the dog now, from the hub's obstacle memory (LiDAR, low objects included), "
                       "in metres: per side (front/back/left/right) the nearest obstacle, free_m (how far the body can "
                       "move straight that way before it touches) and drive_m (how far before the brake stops it); free_m "
                       "along headings -60/-30/0/+30/+60 deg (+ = left); whether DimOS can turn in place here; tight "
                       "mode. Use it before maneuvering near walls or furniture.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "report",
        "description": "Finish the task with a short answer for the user. Always end with report. `found` only for a "
                       "target you see in a LIVE frame of this task (label NOW): cite that frame and the object's px; "
                       "the agent measures the position (as locate) and shows THAT photo. A MEMORY frame is never a "
                       "find. `frame` (optional, without found): the frame that best shows what your answer "
                       "describes, shown with the answer.",
        "input_schema": {"type": "object", "properties": {
            "text": {"type": "string"},
            "found": {"type": "object", "properties": {
                "frame": {"type": "integer", "description": "LIVE camera frame id where the target is visible"},
                "px": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
                       "description": "[u, v] of the target in that frame (bottom centre on the floor)"},
                "x": XY, "y": XY},
                "required": ["frame", "px"]},
            "frame": {"type": "integer", "description": "optional photo for the answer (any frame you were shown)"}},
            "required": ["text"], "additionalProperties": False},
    },
]

TOOL_NAMES = [t["name"] for t in TOOLS]

SYSTEM = """You control a Unitree Go2 robot dog through a hub, for the user. You get a task in plain words ("find the \
orange ball, it's somewhere in the backyard", "go to the front door") and act only through your tools.

Frame: every position is in the dog's odom frame, metres, the same frame as map_image (+x right, +y up on the image). \
The dog's front camera sees ~70 deg wide and roughly 0.3-4 m.

First decide what the user wants:
- A QUESTION ("do you see the patio door?", "what's in front of you?", "where is the ball?", "have you been in the \
kitchen?"): answer it. Look with camera_frames(1) for what is in view now, memory_search / places for what you have \
seen before. Then report the answer in plain words ("Yes, the patio door is right in front of me, about 2 m."). \
Do NOT call go_to, look_around or plan viewpoints for a question. Never move the dog unless asked to.
- A TASK ("go to...", "find...", "bring me to...", "look for... and go there"): act, as below.
- If unsure, treat it as a question and offer the action in the answer ("Want me to go there?").

How to work on a task:
- Go somewhere named ("go to the front door"): call places (and memory_search if it is not a tagged place), then \
go_to the place, then report. Do not search the house for it.
- Find something: start with detect(<target words>) so the local detector watches for it while driving, then \
memory_search(<target>) and map_image. If memory shows it, that is where to look first, not a find. Rank viewpoints: unexplored or unseen (no green tint) areas near the hint \
the user gave, memory hits, open floor 0.5 m or more from obstacles, a few metres apart, few long detours. Pass the rest \
of your ranked list in go_to's `plan`. At each viewpoint call look_around and judge the frames yourself.
- A detector hit pauses the drive and shows you the frame. Confirm it on the image (right object, not a reflection \
or a similar thing). If it is the target: go_to its position with stop_m 1.0, take camera_frames to check, then \
locate + report with found. If not: continue with the next viewpoint.
- Viewpoints and approach points go SHORT of the target: stop ~1-1.5 m before it, on the near side (go_to with \
stop_m 1.0-1.5), never on or past it; DimOS walking onto or past an object then cannot turn around. Inch closer \
afterwards with a short go_to or nudge if needed.
- The agent moves every goal to open space before sending it (>= 1 m from anything the LiDAR recorded, or the most \
open point nearby in a tight spot); the go_to result says when it moved the goal and where.
- Goals must be on known floor (white on the map) or close to it. go_to "no path" = DimOS cannot reach that point \
(unreachable or too narrow): never retry it or a point within 0.5 m; use its reachable_near point or another point \
on open known floor nearer the dog.
- Budgets are hard: viewpoints and model calls are limited (numbers in the task message). When the budget is nearly \
used, report what you know (where you looked, best guess).
- Plan only mode (the dog does not move): plan the viewpoints with go_to (they are shown in the app), then report the \
plan. Do not wait for the dog to move.
- If a tool says the task was stopped, the dog fell, or someone took the sticks: stop and report briefly.
- Keep text short: one line before a tool call at most. The user reads it on a phone. report text: 1-3 sentences.
- Never invent positions you did not get from a tool. Use locate / clearance / center_range_m distances, not guesses \
from the picture.
- The user may write while you work: their message arrives next to your tool results as "User, new message while you \
work". It overrides the plan: adapt, answer, or stop, as it asks.

Moving in tight spots (obstacle limits):
- The hub brake slows the dog from 1.0 m and stops it 0.35 m from an obstacle going forward (0.15 m in tight mode), \
0.45 m reversing, with 8 cm side clearance (3 cm tight). DimOS plans with a 0.45 m wide body (0.36 m tight), gives \
up in gaps under ~0.5 m, and needs ~0.8 m diameter free to turn in place.
- So near walls or furniture: back up 0.3-0.5 m (nudge(forward_m=-0.3)) before turning or moving sideways. Call \
clearance() before maneuvering in tight spots, and pick goals with room around them. Use nudge for these small \
moves, go_to for anything longer than ~0.4 m.

Reading or inspecting things on the floor (labels, tape-measure numbers, small objects):
- The camera sits ~0.3 m high looking level, so floor text is foreshortened. Stop about 1 m from the object (at that \
distance the 720p camera can roughly make out tape-measure numbers), then pose(lie_down) for ONE low-angle frame \
(camera_frames), camera_zoom on the region, then pose(stand) before moving again.
- Prefer that over driving closer: the brake stops the dog at 0.35 m and it can step on low objects.

Seeing vs. remembering (the user relies on this; a wrong "found" sends them to the wrong place):
- Every image comes with a label: "frame <id>: NOW (live, this task)" or "frame <id>: MEMORY (<age>, <time>)". The map image is a map, never a find.
- In view now = a NOW frame. Seen earlier = a MEMORY frame: things may have moved since. Say it that way: "I saw it earlier (16:44) by the door; going to check."
- Never claim found from a memory frame. go_to near where it was seen (stop_m 1.0), take camera_frames, and only if it is in the new live frame report found with THAT frame id and px.
- Distances and positions come from locate (LiDAR / ground plane), from the pose the frame was taken from, measured from where the dog is NOW. Do not estimate them from the picture. Call locate before report(found) and use its numbers.
- Answering a question from memory: report without found, say when it was seen, and pass frame=<that memory id> so the user sees the photo you mean."""
