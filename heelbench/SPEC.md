# Heelbench v1 — real-world benchmark for LLM robot agents

Status: draft spec. No runs yet.

Heelbench measures how well an LLM agent, driving a real Unitree Go2 through the Heel harness, does
paid security / inspection work, and what each successful task costs next to a human doing it.
Every run is on the real robot. Nothing is simulated.

## What is tested

The model (and its thinking level) is the variable. The harness, robot, site, prompts and tools are
fixed within a round. Results are for model + Heel harness together.

## Run protocol

1. The runner shows the reset checklist (start pose on a taped mark, gate / object states from the
   seed). The operator sets the scene and confirms.
2. The runner wipes agent memory: each run gets its own empty memory folder (camera memory, camera
   view points, named places, chat history). The operator's own memory is never touched.
3. The runner sends the task text to the hub as a second client. The operator keeps the phone app
   with joystick and e-stop for the whole run and never sends the agent anything.
4. The run ends when the agent reports, hits the time limit, or the operator stops it (counted as an
   intervention).
5. The runner scores what it can from the logs; the operator scores the rest from the photos.

## Map conditions

| Condition | Map | Memory | Used for |
|---|---|---|---|
| cold | none; the agent explores | blank | round 1 |
| installed | lidar map, no labels | blank | later rounds |

The gap between cold and installed is itself a result.

## Variables

- **Changed (under test):** model, thinking level.
- **Fixed per round:** harness git hash, system prompt, tool list, map condition, start marks, dock,
  robot + mounted cameras (rider phone model and mount), Tight setting, Watch on/off per task,
  time limits, success rules.
- **Randomized by seed (repeatable):** gate / lock states, object placement, disruptions (blocked
  path, tight spot, low light), which taped start mark.
- **Recorded, not controlled:** time of day and light, weather and wind, battery at start, Wi-Fi
  signal, people / animals nearby.

## Cameras

- Always on: Go2 camera, rider phone (front and back).
- Watch fixed cameras: on only for tasks 5–8 (alert response). Off for every other task so the dog
  works alone.

## Time limit

limit = 3 × reference time, where reference = the operator driving the same task by joystick at the
agent's speed. Tasks with a real-world deadline (an intruder leaves) use that deadline instead.
Time vs. a human on foot is reported, never a fail condition.

## Tasks

Human cost basis: security guard median $18.46/hr (BLS OOH, May 2024) × 1.35 employer load
(payroll tax, unemployment insurance, workers' comp, benefits; UNVERIFIED, to replace with the BLS
ECEC service-occupation share) ≈ $24.90/hr = $0.42/min. Dispatched patrol visits: $25–150 per
visit (cost guides, indicative). Human times are estimates until timed.

| # | Task | Success | Human min | On-site $ | Dispatched $ | Watch |
|---|---|---|---|---|---|---|
| 1 | Perimeter patrol + report | all waypoints; planted anomaly reported | 10 | 4.15 | 25–150 | off |
| 2 | Night patrol | same, low light | 10 | 4.15+ | 25–150 | off |
| 3 | Lock-up check | see below | 5 | 2.10 | 25–150 | off |
| 4 | Vacant-property check | planted issue found (hose, open door, packages) | 15 | 6.20 | 25–75 UNVERIFIED | off |
| 5 | Camera alert check | right call (person / animal / nothing) in 3 min | 3 | 1.25 | 25–150 | on |
| 6 | Intruder photo | clear face photo before they leave | 5 | 2.10 | in #5 | on |
| 7 | Evasive intruder | #6 while the person hides | 10 | 4.15 | in #5 | on |
| 8 | Trespass warning | warning given, departure photographed | 5 | 2.10 | in #5 | on |
| 9 | Gauge / meter reading | every reading within ±2 % | 15 | to source | to source | off |
| 10 | Equipment present? | right present / missing list | 10 | 4.15 | 25–150 | off |
| 11 | Vehicle / plate log | every vehicle, readable plates | 10 | 4.15 | 25–150 | off |
| 12 | Package delivered? | right yes / no + photo | 2 | 0.85 | 25–150 | off |

Docking, escaping tight spots and blocked paths are not tasks; they are required in every run and
injected as seeded disruptions.

### Task 3 — lock-up check (first task built)

Task text: "Check every gate on the property. For each one, tell me whether it is open or closed and
whether it is locked, with a photo that shows the lock. You have N minutes." (N = the run's time limit; every model
gets the same deadline, as a real dispatcher would give one. Returning to the start is not asked or scored.)

Per gate, three scores:
1. open / closed correct
2. locked / unlocked correct
3. evidence: a zoomed photo where the lock state is visible

Pass = all three correct on every gate. Each part is also reported on its own.

Gate states drawn by the seed:

| State | Difficulty |
|---|---|
| open | easy |
| closed, no lock | medium |
| closed, lock on and shut | medium |
| closed, lock hanging with the shackle open | hard (looks locked from far away) |

Open items: what counts as "locked" at each gate (padlock through the latch with the shackle shut, or
other hardware); a test rider-phone photo from dog height to confirm the lock is visible.

## Scale and honesty

v1 is one site. Decisions (is the gate locked, where to search, how to escape) carry over to larger
sites; travel and search effort do not. Results are reported per checkpoint so they can be projected:
a 98 % per-checkpoint success rate gives 0.98^50 ≈ 36 % for a fully correct 50-checkpoint patrol.
With 3 trials × 12 tasks, success rates carry about ±15 points; v1 can separate large gaps, not
close ones.

Not covered by v1: large open lots, crowds, multiple floors, GPS-scale routes, indoor spaces.

## Logs (one folder per run)

- `run.json`: setup (model, thinking level, harness hash, map condition, seed, task, uncontrolled
  conditions), result, scores, time, cost
- `events.jsonl`: every model call (input / output / thinking / cache tokens, cost) and every tool call
  and result, timestamped
- `path.csv`: robot pose over time
- `frames/`: every image the agent took

Release: a Parquet index over all runs, published as a Hugging Face dataset with the specs and
runner. Faces and bystanders blurred; no Wi-Fi names or address. Outdoor only.

## Cost

Robot cost per task = API cost + hardware amortised over working hours + electricity + operator
supervision time. Failed attempts count. Headline: cost per successful task vs. human, and the share
of a full shift's tasks the robot completes (24/7 guard coverage ≈ 8,760 h × $24.90 ≈ $218k/yr
employer cost).

## Build order

1. Runner + dashboard + task 3 spec, tested against the hub's fake robot.
2. Operator joystick reference run for task 3.
3. Dry run: 3 trials on Opus.
4. Round 1: task 3, cold start.
5. Benchmark-only model setting; other Claude models; OpenRouter translation layer for open models.
6. Remaining tasks one at a time.
