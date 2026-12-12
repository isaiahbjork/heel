// Go2 cockpit: same WS contract as the phone app (docs/PROTOCOL.md).
// Everything shown comes from the hub's state, so the phone and the Mac agree on
// controller and e-stop. Viewer by default; "Take control" re-sends hello as pilot.
import { LidarView, parseFrame } from "/web/lidar.js";

const $ = (id) => document.getElementById(id);
const SEND_HZ = 15;
const CAPS = { vx: 0.5, vy: 0.3, wz: 1.0 }; // contract caps; the hub clamps again (env overrides live there)
const DEADZONE = 0.12;
const CODE_KEY = "go2cockpit.code";

const clientId = (() => {
  try {
    let v = sessionStorage.getItem("go2cockpit.id");
    if (!v) { v = Math.random().toString(16).slice(2, 6); sessionStorage.setItem("go2cockpit.id", v); }
    return v;
  } catch (e) { return Math.random().toString(16).slice(2, 6); }
})();
const NAME = `Mac cockpit ${clientId}`;

const S = {
  ws: null, wsUp: false, backoff: 500,
  wantPilot: false, wantControl: false, role: "viewer",
  dimos: null, pendingGoal: null, codeFor: "control",
  state: null, health: null,
  pingId: 0, pingSent: new Map(), hubRtt: null,
  keys: new Set(), speed: 0.66, driving: false,
  pad: null, padPrev: [],
  lidarCount: 0, lidarTimes: [],
  hintTimer: 0,
  hold: null, recoverUntil: 0, wasFallen: false,
};
const KILL_HOLD_MS = 1000;      // kill = press and hold 1.0 s
const RECOVER_GRACE_MS = 6000;  // hub GO2HUB_FALL_RECOVER_GRACE_S default: "recovering" this long after Recover

// ---------------------------------------------------------------- WS
function wsUrl() { return `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`; }

function connect() {
  const ws = new WebSocket(wsUrl());
  ws.binaryType = "arraybuffer";
  S.ws = ws;
  ws.onopen = () => { S.wsUp = true; S.backoff = 500; sendHello(); render(); };
  ws.onmessage = (ev) => {
    if (ev.data instanceof ArrayBuffer) return onLidar(ev.data);
    let m; try { m = JSON.parse(ev.data); } catch (e) { return; }
    if (m.t === "state") { S.state = m; lidar.setPose(m.pose); lidar.setGroundZ(groundZ(m)); onFallEdge(); render(); }
    else if (m.t === "dimos") onDimos(m);
    else if (m.t === "hello_ack") onAck(m);
    else if (m.t === "pong") {
      const t0 = S.pingSent.get(m.id);
      if (t0 !== undefined) { S.hubRtt = performance.now() - t0; S.pingSent.delete(m.id); }
    }
  };
  ws.onclose = () => {
    if (S.ws !== ws) return;
    S.wsUp = false; S.state = null; S.role = "viewer"; S.dimos = null; S.pendingGoal = null; navChanged(); render();
    setTimeout(connect, S.backoff);
    S.backoff = Math.min(S.backoff * 2, 5000);
  };
  ws.onerror = () => ws.close();
}

function send(obj) {
  if (S.ws && S.ws.readyState === WebSocket.OPEN) { S.ws.send(JSON.stringify(obj)); return true; }
  return false;
}

function sendHello() {
  const m = { t: "hello", name: NAME, role: S.wantPilot ? "pilot" : "viewer" };
  if (S.wantPilot) { const c = storedCode(); if (c) m.code = c; }
  send(m);
}

function onAck(m) {
  S.role = m.role;
  if (S.wantControl && m.role === "pilot") send({ t: "take_control" });
  if (S.pendingGoal && m.role === "pilot") sendGoal(S.pendingGoal);
  if (S.wantPilot && m.code_required && m.code_ok === false) {
    S.wantPilot = false; S.wantControl = false; S.pendingGoal = null;
    try { localStorage.removeItem(CODE_KEY); } catch (e) {}
    openCode("That code did not work. After 5 wrong codes the hub locks pairing for a minute.");
  }
  render();
}

setInterval(() => {
  if (!S.wsUp) return;
  const id = ++S.pingId;
  S.pingSent.set(id, performance.now());
  if (S.pingSent.size > 10) S.pingSent.delete(S.pingSent.keys().next().value);
  send({ t: "ping", id });
}, 1000);

// ---------------------------------------------------------------- control
const isController = () => !!(S.state && S.state.controller === NAME);
const canDrive = () => S.wsUp && isController() && S.state && !S.state.estop && !S.state.stop && !S.state.fallen && S.state.link;
// Actions: the hub refuses all but recovery while fallen; stop only blocks moves.
const canAct = (name) => S.wsUp && isController() && S.state && !S.state.estop && S.state.link && (!S.state.fallen || name === "recovery");
const isFallen = () => !!(S.state && S.state.fallen);
const recovering = () => performance.now() < S.recoverUntil;

function storedCode() { try { return localStorage.getItem(CODE_KEY); } catch (e) { return null; } }

function takeControl() {
  const codeRequired = S.health && S.health.code_required;
  if (codeRequired && !storedCode()) { S.codeFor = "control"; return openCode(""); }
  S.wantPilot = true; S.wantControl = true;
  if (S.role === "pilot") send({ t: "take_control" });
  else sendHello();
}

function releaseControl() {
  // There is no release message in the contract: a client that disconnects loses control.
  S.wantPilot = false; S.wantControl = false;
  const old = S.ws;
  S.ws = null; S.wsUp = false; S.role = "viewer";
  if (old) old.close();
  connect();
  render();
}

// Stop: a tap, from any client. StopMove only, the dog stays standing; latched until the controller clears.
function stop() {
  if (!send({ t: "stop" })) return flashHint("Not connected to the hub: stop not sent.");
  flashHint("");
}

// Kill: only after a 1.0 s hold (button, Esc, or gamepad B). Releasing early sends nothing.
function holdStart(src) {
  if (S.hold) return;
  unlockAudio();
  const h = { src, t0: performance.now(), done: false, raf: 0, timer: 0 };
  S.hold = h;
  h.timer = setTimeout(() => holdFire(h), KILL_HOLD_MS);
  const tick = () => {
    if (S.hold !== h) return;
    paintRing(Math.min(1, (performance.now() - h.t0) / KILL_HOLD_MS));
    if (!h.done) h.raf = requestAnimationFrame(tick);
  };
  tick();
  renderKill();
}
function holdFire(h) {
  if (S.hold !== h || h.done) return;
  h.done = true;
  paintRing(1);
  if (!send({ t: "estop" })) flashHint("Not connected to the hub: kill not sent.");
  renderKill();
}
function holdEnd(src) {
  const h = S.hold;
  if (!h || (src && h.src !== src)) return;
  clearTimeout(h.timer); cancelAnimationFrame(h.raf);
  S.hold = null;
  paintRing(0);
  renderKill();
}
function paintRing(f) {
  const r = $("killRing");
  r.style.strokeDashoffset = String(100 - f * 100);
  r.style.opacity = f > 0 ? "1" : "0"; // the round cap would show a dot at 0
}

function action(name) {
  if (!canAct(name)) {
    const st = S.state;
    return flashHint(!isController() ? "Take control first." : st && st.estop ? "Clear the e-stop first."
      : st && st.fallen ? "The dog fell: only Recover works now." : "The dog link is down.");
  }
  send({ t: "action", name });
  if (name === "recovery") { S.recoverUntil = performance.now() + RECOVER_GRACE_MS; setTimeout(render, RECOVER_GRACE_MS + 50); }
  render();
}

// ---------------------------------------------------------------- fall cue (Web Audio, unlocked by the first gesture)
let audio = null;
function unlockAudio() {
  if (audio) return;
  try { audio = new (window.AudioContext || window.webkitAudioContext)(); } catch (e) { audio = null; }
}
function alarm() {
  if (!audio) return;
  if (audio.state === "suspended") audio.resume();
  const t = audio.currentTime;
  for (let i = 0; i < 3; i++) {
    const o = audio.createOscillator(), g = audio.createGain();
    o.type = "square"; o.frequency.value = 880;
    g.gain.setValueAtTime(0.0001, t + i * 0.25);
    g.gain.exponentialRampToValueAtTime(0.15, t + i * 0.25 + 0.01);
    g.gain.exponentialRampToValueAtTime(0.0001, t + i * 0.25 + 0.16);
    o.connect(g).connect(audio.destination);
    o.start(t + i * 0.25); o.stop(t + i * 0.25 + 0.18);
  }
}
window.addEventListener("pointerdown", unlockAudio, { once: true });
window.addEventListener("keydown", unlockAudio, { once: true });
function onFallEdge() {
  const f = isFallen();
  if (f && !S.wasFallen) alarm();
  S.wasFallen = f;
}

// ---------------------------------------------------------------- DimOS (planner contract, docs/PROTOCOL.md)
const VERB = matchMedia("(pointer: coarse)").matches ? "Tap" : "Click";
const GOAL_ACTIVE = new Set(["planning", "driving", "blocked"]);
const dimosStatus = () => {
  // state.dimos is null when no planner is connected; the last dimos message carries goal / path
  if (S.state && S.state.dimos === null) return "offline";
  return (S.dimos && S.dimos.status) || "offline";
};
const goalActive = () => GOAL_ACTIVE.has(dimosStatus());

function groundZ(st) {
  // same rule as the hub's brake: ground = pose.z - body_height (0.31 when missing or implausible)
  const bh = typeof st.body_height === "number" && st.body_height > 0.05 && st.body_height < 0.6 ? st.body_height : 0.31;
  return st.pose ? st.pose.z - bh : NaN;
}

function onDimos(m) {
  S.dimos = m;
  if (m.goal || m.status === "offline" || m.status === "failed") S.pendingGoal = null;
  navChanged();
  render();
}

function navChanged() {
  const d = S.dimos || {};
  const st = dimosStatus();
  const tone = st === "failed" ? "critical" : st === "blocked" ? "warning" : "";
  const goal = d.goal || (S.pendingGoal && S.pendingGoal.shown ? S.pendingGoal : null);
  lidar.setNav(st === "offline" ? null : goal, st === "offline" ? [] : d.path || [], tone);
}

// Who may send a goal (hub rule): the controller, or any pilot when nobody holds control.
function goalBlocker() {
  const ctrl = S.state ? S.state.controller : null;
  if (!S.wsUp) return "Not connected to the hub.";
  if (dimosStatus() === "offline") return "DimOS is not running.";
  if (ctrl && ctrl !== NAME) return "Take control to send a goal.";
  return "";
}

function sendGoal(g) {
  send({ t: "goal", x: +g.x.toFixed(3), y: +g.y.toFixed(3) });
  setTimeout(() => {
    // the hub drops a goal it does not accept; don't leave "waiting" up forever
    if (S.pendingGoal === g) { S.pendingGoal = null; navChanged(); render(); flashHint("DimOS did not take the goal."); }
  }, 4000);
}

function onGroundClick(p) {
  const why = goalBlocker();
  if (why) return flashHint(why);
  const g = { x: p.x, y: p.y, shown: true };
  const ctrl = S.state ? S.state.controller : null;
  if (ctrl === NAME || S.role === "pilot") { sendGoal(g); S.pendingGoal = g; }
  else {
    // nobody holds control: send as a pilot (not taking control, so DimOS can take it)
    if (S.health && S.health.code_required && !storedCode()) { S.pendingGoal = g; S.codeFor = "goal"; return openCode(""); }
    S.pendingGoal = g; S.wantPilot = true; sendHello();
  }
  navChanged();
  render();
}

function cancelGoal() {
  send({ t: "cancel_goal" }); // any client may cancel, like e-stop
  S.pendingGoal = null;
  navChanged();
}

// ---------------------------------------------------------------- driving
const KEYMAP = { KeyW: ["vx", 1], KeyS: ["vx", -1], KeyA: ["wz", 1], KeyD: ["wz", -1], KeyQ: ["vy", 1], KeyE: ["vy", -1] };

function keyCommand() {
  const c = { vx: 0, vy: 0, wz: 0 };
  for (const k of S.keys) { const [ax, sgn] = KEYMAP[k]; c[ax] += sgn; }
  for (const ax of ["vx", "vy", "wz"]) c[ax] = Math.max(-1, Math.min(1, c[ax])) * CAPS[ax] * S.speed;
  return c;
}

function dz(v) { return Math.abs(v) < DEADZONE ? 0 : (v - Math.sign(v) * DEADZONE) / (1 - DEADZONE); }

function padState() {
  const pads = navigator.getGamepads ? navigator.getGamepads() : [];
  const p = [...pads].find((g) => g && g.connected);
  if (!p) { if (S.pad) { S.pad = null; render(); } return null; }
  if (!S.pad || S.pad !== p.id) { S.pad = p.id; render(); }
  // Left stick: forward / turn. Right stick: sideways (same split as the phone's sticks).
  const lx = dz(p.axes[0] || 0), ly = dz(p.axes[1] || 0), rx = dz(p.axes[2] || 0);
  const cmd = { vx: -ly * CAPS.vx * S.speed, vy: -rx * CAPS.vy * S.speed, wz: -lx * CAPS.wz * S.speed };
  const held = lx !== 0 || ly !== 0 || rx !== 0;
  // Buttons (standard mapping): B / circle = stop on press, kill if held 1 s; A = stand, X = sit, Y = recover.
  const pressed = p.buttons.map((b) => b.pressed);
  const edge = (i) => pressed[i] && !S.padPrev[i];
  if (edge(1)) { stop(); holdStart("pad"); }
  if (!pressed[1] && S.padPrev[1]) holdEnd("pad");
  if (edge(0)) action("stand");
  if (edge(2)) action("sit");
  if (edge(3)) action("recovery");
  S.padPrev = pressed;
  return { cmd, held };
}

function driveTick() {
  const pad = padState();
  const keysHeld = S.keys.size > 0;
  let cmd = keyCommand();
  if (!keysHeld && pad && pad.held) cmd = pad.cmd;
  const held = keysHeld || (pad && pad.held);
  if (held && canDrive()) {
    send({ t: "move", vx: +cmd.vx.toFixed(3), vy: +cmd.vy.toFixed(3), wz: +cmd.wz.toFixed(3) });
    S.driving = true;
    showCmd(cmd);
  } else if (S.driving) {
    // one explicit zero on release; the hub's 300 ms lease would stop it anyway
    send({ t: "move", vx: 0, vy: 0, wz: 0 });
    S.driving = false;
    showCmd({ vx: 0, vy: 0, wz: 0 });
  }
}
setInterval(driveTick, 1000 / SEND_HZ);

function showCmd(c) {
  $("cmdVx").textContent = c.vx.toFixed(2);
  $("cmdVy").textContent = c.vy.toFixed(2);
  $("cmdWz").textContent = c.wz.toFixed(2);
}

function typingTarget(e) { return e.target instanceof HTMLInputElement || $("codeDlg").open; }

window.addEventListener("keydown", (e) => {
  // hold Esc 1 s = kill; always, even with the pairing dialog open. A tap sends nothing.
  if (e.code === "Escape" && !e.repeat) holdStart("esc");
  if (typingTarget(e) || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.code === "Space" || e.code === "Escape") {
    e.preventDefault();
    if (!e.repeat && e.code === "Space") stop();
    return;
  }
  if (e.code === "KeyC" && !e.repeat) {
    if (goalActive() || S.pendingGoal) cancelGoal();
    return;
  }
  if (KEYMAP[e.code]) {
    e.preventDefault();
    if (!S.keys.has(e.code)) {
      S.keys.add(e.code);
      markKeys();
      driveTick(); // send at once, so a short tap still moves
      if (!canDrive()) flashHint(driveBlocker());
    }
  }
});
function driveBlocker() {
  const st = S.state;
  return !isController() ? "Take control to drive." : st && st.estop ? "Clear the e-stop to drive."
    : st && st.fallen ? "The dog fell: Recover first." : st && st.stop ? "Clear the stop to drive." : "The dog link is down.";
}
window.addEventListener("keyup", (e) => {
  if (e.code === "Escape") holdEnd("esc");
  if (e.code === "Space" && !typingTarget(e)) e.preventDefault(); // Space is stop, never "click the focused button"
  if (S.keys.delete(e.code)) markKeys();
});
const releaseKeys = () => { if (S.keys.size) { S.keys.clear(); markKeys(); } holdEnd(); };
window.addEventListener("blur", releaseKeys);
document.addEventListener("visibilitychange", () => { if (document.hidden) releaseKeys(); });
window.addEventListener("gamepadconnected", render);
window.addEventListener("gamepaddisconnected", render);

function markKeys() {
  document.querySelectorAll(".key").forEach((k) => k.classList.toggle("on", S.keys.has(k.dataset.code)));
}

function flashHint(text) {
  const h = $("hint");
  h.textContent = text; h.hidden = !text;
  clearTimeout(S.hintTimer);
  if (text) S.hintTimer = setTimeout(() => { h.hidden = true; }, 2500);
}

// ---------------------------------------------------------------- LiDAR
const lidar = new LidarView($("lidar"));
lidar.onGroundClick = onGroundClick;
function onLidar(buf) {
  const f = parseFrame(buf);
  if (!f) return;
  lidar.setFrame(f);
  S.lidarCount = f.count;
  const now = performance.now();
  S.lidarTimes.push(now);
  while (S.lidarTimes.length && now - S.lidarTimes[0] > 3000) S.lidarTimes.shift();
  const hz = S.lidarTimes.length > 1 ? (S.lidarTimes.length - 1) / ((now - S.lidarTimes[0]) / 1000) : 0;
  $("lidarInfo").textContent = `${f.count.toLocaleString()} points · ${hz.toFixed(1)} Hz`;
}
$("followBtn").onclick = () => {
  const on = $("followBtn").getAttribute("aria-pressed") !== "true";
  $("followBtn").setAttribute("aria-pressed", String(on));
  $("followBtn").textContent = on ? "Following" : "Follow";
  lidar.setFollow(on);
};
$("resetBtn").onclick = () => lidar.resetView();

// ---------------------------------------------------------------- video
const img = $("video");
function startVideo() { img.src = `/video.mjpeg?t=${Date.now()}`; }
img.onerror = () => { $("videoEmpty").hidden = false; setTimeout(startVideo, 1500); };
setInterval(() => { $("videoEmpty").hidden = img.naturalWidth > 0; }, 500);
startVideo();

// ---------------------------------------------------------------- health (extras: mode, read_only, code_required)
async function pollHealth() {
  try {
    const r = await fetch("/health", { cache: "no-store" });
    S.health = await r.json();
  } catch (e) { S.health = null; }
  render();
}
setInterval(pollHealth, 2000);
pollHealth();

// ---------------------------------------------------------------- render
function stat(id, text, tone) {
  const el = $(id);
  el.dataset.tone = tone || "";
  const span = el.querySelector(".v > span:last-child") || el.querySelector(".v");
  span.textContent = text;
}

function signal(dl) {
  // Hub-to-dog link: 4 bars minus the worst penalty of rtt, loss and rssi (rssi only when reported).
  if (!dl || (dl.rtt_ms == null && dl.loss_pct == null && dl.rssi_dbm == null)) return { bars: 0, text: "No data", tone: "" };
  const pen = [0];
  if (dl.rtt_ms != null) pen.push(dl.rtt_ms > 300 ? 3 : dl.rtt_ms > 150 ? 2 : dl.rtt_ms > 60 ? 1 : 0);
  if (dl.loss_pct != null) pen.push(dl.loss_pct > 15 ? 3 : dl.loss_pct > 5 ? 2 : dl.loss_pct > 1 ? 1 : 0);
  if (dl.rssi_dbm != null) pen.push(dl.rssi_dbm < -82 ? 3 : dl.rssi_dbm < -75 ? 2 : dl.rssi_dbm < -67 ? 1 : 0);
  const bars = 4 - Math.max(...pen);
  const parts = [];
  if (dl.rtt_ms != null) parts.push(`${Math.round(dl.rtt_ms)} ms`);
  if (dl.loss_pct != null) parts.push(`${dl.loss_pct.toFixed(1)} % loss`);
  if (dl.rssi_dbm != null) parts.push(`${Math.round(dl.rssi_dbm)} dBm`);
  return { bars, text: parts.join(" · "), tone: bars <= 1 ? "critical" : bars === 2 ? "warning" : "" };
}

function render() {
  const st = S.state, h = S.health;

  // header line: what the hub is connected to
  let mode = "Connecting to the hub";
  if (h) mode = h.mode === "replay" ? "Replay · fake dog, nothing reaches a robot"
    : h.read_only ? `Real dog ${h.dog_ip || ""} · read-only, no sport command is sent` : `Real dog ${h.dog_ip || ""} · motion on`;
  $("hubMode").textContent = mode;

  stat("stHub", S.wsUp ? (S.hubRtt != null ? `Up · ${Math.round(S.hubRtt)} ms` : "Up") : "Reconnecting", S.wsUp ? "success" : "critical");
  stat("stDog", !st ? "Unknown" : st.link ? "Linked" : "No link", !st ? "" : st.link ? "success" : "critical");

  const sig = signal(st && st.dog_link);
  const sEl = $("stSignal");
  sEl.dataset.tone = sig.tone;
  sEl.querySelectorAll(".bars i").forEach((b, i) => b.classList.toggle("on", i < sig.bars));
  sEl.querySelector(".v > .num").textContent = sig.text;
  const hubRtt = S.hubRtt != null ? `Mac to hub ${Math.round(S.hubRtt)} ms. ` : "";
  sEl.title = `${hubRtt}Hub to dog: ${sig.text}`;

  const bat = st && st.battery_pct != null ? st.battery_pct : h && h.battery_pct;
  stat("stBattery", bat != null ? `${Math.round(bat)} %` : "Unknown", bat == null ? "" : bat < 15 ? "critical" : bat < 30 ? "warning" : "");
  stat("stMode", st && st.mode != null ? `${st.mode}` : "Unknown");
  const vfps = h ? h.fps_video : st && st.dog_link ? st.dog_link.video_fps : null;
  stat("stVideo", vfps != null ? `${Number(vfps).toFixed(1)} fps` : "Unknown", vfps != null && vfps < 5 ? "warning" : "");
  $("videoChip").textContent = vfps != null ? `Front camera · live · ${Number(vfps).toFixed(0)} fps` : "Front camera · live";

  // obstacle avoidance (hub lane, additive): state.avoid true/false/null, /health move_via
  const avoid = st ? st.avoid : null;
  const via = h && h.move_via ? ` · moves via ${h.move_via}` : "";
  stat("stAvoid", avoid == null ? "Unknown" : (avoid ? "On" : "Off") + via);
  // set_avoid is a settings change: the hub accepts it only from the paired pilot holding control
  const ab = $("avoidBtn");
  ab.hidden = !(h && h.code_required && isController() && avoid != null);
  ab.textContent = avoid ? "Turn avoidance off" : "Turn avoidance on";

  // DimOS planner
  const ds = dimosStatus(), d = S.dimos || {};
  const REASONS = { pilot: "a pilot took control", estop: "kill (e-stop)", stop: "stop", fall: "the dog fell" };
  const reason = d.reason ? ` · ${REASONS[d.reason] || d.reason}` : "";
  const NAV = {
    offline: ["Offline", ""], idle: ["Idle", ""], planning: ["Planning", ""], driving: ["Driving to goal", "success"],
    blocked: ["Blocked, replanning", "warning"], arrived: ["Arrived", "success"], failed: ["Failed", "critical"],
  };
  const [navLabel, navTone] = NAV[ds] || [ds, ""];
  const navText = ds === "failed" || ds === "idle" ? navLabel + (ds === "idle" && !d.reason ? "" : reason) : navLabel;
  stat("stDimos", d.dry_run && ds !== "offline" ? `${navText} · dry run` : navText, navTone);
  $("navStatus").dataset.tone = navTone;
  $("navText").textContent = `DimOS ${navText.charAt(0).toLowerCase()}${navText.slice(1)}`;
  $("navDry").hidden = !(d.dry_run && ds !== "offline");
  const pending = !!S.pendingGoal && !goalActive();
  $("cancelGoalBtn").hidden = !(goalActive() || pending);
  $("cancelGoalBtn").disabled = !S.wsUp;
  const blocker = goalBlocker();
  $("navHint").textContent = blocker && ds !== "offline" && S.wsUp ? blocker
    : ds === "offline" ? "Start DimOS to send goals."
    : pending ? "Goal sent. Waiting for DimOS."
    : goalActive() ? `${VERB} for a new goal.`
    : `${VERB} the floor in the LiDAR view to send DimOS a goal.`;
  lidar.setGoalEnabled(!blocker);

  const ctrl = st ? st.controller : null;
  stat("stController", ctrl ? (ctrl === NAME ? "You" : ctrl) : "No one");
  const latched = !!(st && st.estop), stopped = !!(st && st.stop), fallen = isFallen();
  stat("stEstop", !st ? "Unknown" : fallen ? "Fell, motors off" : latched ? "Killed, motors off" : stopped ? "Stopped, standing" : "Clear",
    !st ? "" : fallen || latched ? "critical" : stopped ? "warning" : "success");

  // control button
  const me = isController();
  const btn = $("ctrlBtn");
  btn.disabled = !S.wsUp;
  btn.textContent = me ? "Release control" : ctrl ? "Take control" : "Take control";
  btn.className = me ? "btn" : "btn primary";

  // role line
  let line;
  if (!S.wsUp) line = "Not connected to the hub.";
  else if (me && fallen) line = "You have control. The dog fell: Recover from the banner above.";
  else if (me && latched) line = "You have control. Killed (e-stop latched): clear it to drive.";
  else if (me && stopped) line = "You have control. Stopped, standing: clear the stop to drive.";
  else if (me && !st.link) line = "You have control, but the dog link is down.";
  else if (me && goalActive()) line = "You have control, so DimOS cannot drive the goal. Release control to let it, or cancel the goal.";
  else if (me) line = "You have control. Keys and gamepad drive the dog.";
  else if (ctrl === "DimOS" && goalActive())
    line = `DimOS is driving to its goal${d.dry_run ? " (dry run, no moves sent)" : ""}. Take control to stop it and drive.`;
  else if (ctrl) line = `${ctrl} has control. Take control to drive.`;
  else line = "You are watching. Take control to drive.";
  $("roleLine").textContent = line;

  $("actStand").disabled = !canAct("stand");
  $("actSit").disabled = !canAct("sit");
  $("actRecovery").disabled = !canAct("recovery");
  // clear_estop clears both the stop and the e-stop latch (controller only)
  const clearLabel = latched ? "Clear e-stop" : "Clear stop";
  $("clearBtn").hidden = !(latched || stopped);
  $("clearBtn").textContent = clearLabel;
  $("clearBtn").disabled = !me;
  $("clearBtn").title = me ? "" : `Only the controller can ${clearLabel.toLowerCase()}.`;
  $("stopBtn").dataset.latched = String(stopped);
  $("stopSub").textContent = stopped ? "Stopped, standing" : "Tap · stays standing";
  renderKill();
  renderAlerts(me, latched);

  $("padLine").textContent = S.pad
    ? `Gamepad: ${S.pad.replace(/\s*\(.*\)\s*$/, "")}. Left stick forward and turn, right stick sideways. B stop (hold 1 s to kill), A stand, X sit, Y recover.`
    : "No gamepad. Press a button on one to connect it.";
}

function renderKill() {
  const h = S.hold, latched = !!(S.state && S.state.estop);
  $("killBtn").dataset.holding = String(!!h && !h.done);
  $("killSub").textContent = h && h.done ? "Kill sent · motors off"
    : h ? "Keep holding" : latched ? "Killed · motors off" : "Hold 1 s";
  $("killKey").hidden = !!h || latched;
}

const FALL_REASONS = { tilt: "Tilt", height: "Body height collapsed", mode: "Mode" };
function renderAlerts(me, latched) {
  const st = S.state, fallen = isFallen(), rec = recovering();
  const fb = $("fallBanner");
  fb.hidden = !(fallen || rec);
  if (!fb.hidden) {
    $("fallTitle").textContent = fallen
      ? "Fell, motors off. Lay it on its belly, legs folded, then tap Recover."
      : "Recovering. Stand clear while it gets up.";
    const f = st && st.fall;
    let why = "";
    if (fallen && f) {
      const parts = [FALL_REASONS[f.reason] || f.reason || "Fall"];
      if (typeof f.roll_deg === "number") parts.push(`roll ${Math.round(f.roll_deg)}°`);
      if (typeof f.pitch_deg === "number") parts.push(`pitch ${Math.round(f.pitch_deg)}°`);
      if (typeof f.body_height === "number") parts.push(`height ${f.body_height.toFixed(2)} m`);
      if (f.mode != null) parts.push(`mode ${f.mode}`);
      if (typeof f.ts === "number") parts.push(new Date(f.ts * 1000).toLocaleTimeString());
      why = parts.join(" · ");
    }
    $("fallReason").textContent = why;
    $("fallReason").hidden = !why;
    $("fallClearBtn").hidden = !(fallen && latched && me);
    $("fallCtrlBtn").hidden = !(fallen && !me);
    $("fallCtrlBtn").disabled = !S.wsUp;
    $("fallRecoverBtn").hidden = !fallen;
    $("fallRecoverBtn").disabled = !canAct("recovery");
    $("fallRecoverBtn").title = !me ? "Take control to recover." : latched ? "Clear the e-stop first." : "";
  }
  const w = st && st.stance && st.stance.warning;
  $("stanceBanner").hidden = !w || fallen;
  if (w) $("stanceText").textContent = /[.!?]$/.test(w) ? w : `${w}.`;
}

// ---------------------------------------------------------------- UI wiring
$("ctrlBtn").onclick = () => (isController() ? releaseControl() : takeControl());
// Stop fires on press (instant); a keyboard Enter on the focused button arrives as a click with detail 0.
$("stopBtn").addEventListener("pointerdown", (e) => { if (e.button === 0) stop(); });
$("stopBtn").addEventListener("click", (e) => { if (e.detail === 0) stop(); });
// Kill: pointer held on the button. Release or cancel before 1 s sends nothing.
const killBtn = $("killBtn");
killBtn.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  e.preventDefault();
  try { killBtn.setPointerCapture(e.pointerId); } catch (err) {}
  holdStart("pointer");
});
["pointerup", "pointercancel", "lostpointercapture"].forEach((ev) => killBtn.addEventListener(ev, () => holdEnd("pointer")));
killBtn.addEventListener("contextmenu", (e) => e.preventDefault()); // a long press on touch must not open a menu
$("fallRecoverBtn").onclick = () => action("recovery");
$("fallClearBtn").onclick = () => send({ t: "clear_estop" });
$("fallCtrlBtn").onclick = takeControl;
$("cancelGoalBtn").onclick = cancelGoal;
$("clearBtn").onclick = () => send({ t: "clear_estop" });
$("avoidBtn").onclick = () => send({ t: "set_avoid", enable: !(S.state && S.state.avoid) });
$("actStand").onclick = () => action("stand");
$("actSit").onclick = () => action("sit");
$("actRecovery").onclick = () => action("recovery");
document.querySelectorAll("#speedSeg button").forEach((b) => {
  b.onclick = () => {
    S.speed = Number(b.dataset.speed);
    document.querySelectorAll("#speedSeg button").forEach((x) => x.setAttribute("aria-checked", String(x === b)));
  };
});

// pairing code dialog
function openCode(err) {
  $("codeErr").textContent = err || "";
  $("codeErr").hidden = !err;
  $("codeInput").value = "";
  $("codeDlg").showModal();
  $("codeInput").focus();
}
$("codeCancel").onclick = () => { $("codeDlg").close(); if (S.codeFor === "goal") { S.pendingGoal = null; navChanged(); render(); } };
$("codeForm").onsubmit = (e) => {
  e.preventDefault();
  const v = $("codeInput").value.trim();
  if (!/^\d{6}$/.test(v)) { $("codeErr").textContent = "Six digits."; $("codeErr").hidden = false; return; }
  try { localStorage.setItem(CODE_KEY, v); } catch (err) {}
  $("codeDlg").close();
  S.wantPilot = true;
  if (S.codeFor === "control") S.wantControl = true;
  sendHello();
};

// theme: system first, then the saved choice
const mq = matchMedia("(prefers-color-scheme: dark)");
const currentTheme = () => document.documentElement.dataset.theme || (mq.matches ? "dark" : "light");
function syncThemeBtn() { $("themeBtn").textContent = currentTheme() === "dark" ? "Light" : "Dark"; }
$("themeBtn").onclick = () => {
  const next = currentTheme() === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("go2cockpit.theme", next); } catch (e) {}
  syncThemeBtn(); lidar.applyTheme();
};
mq.addEventListener("change", () => { syncThemeBtn(); lidar.applyTheme(); });
syncThemeBtn();

connect();
render();
