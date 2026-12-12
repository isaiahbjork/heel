// LiDAR view: GO2LIDR1 frames (odom frame, z up) as a height-coloured point cloud,
// robot pose marker and trail. three.js 0.186.0, vendored in web/vendor/.
import * as THREE from "three";
import { OrbitControls } from "/web/vendor/three-0.186.0/OrbitControls.js";

const MAGIC = "GO2LIDR1";
const HEADER = 20; // 8 magic + uint32 count + float64 ts, little-endian
const MAX_POINTS = 30000;
const TRAIL_MAX = 2000;
const PATH_MAX = 400; // contract: at most 200 points; headroom
const CLICK_SLOP_PX = 6; // pointer travel that still counts as a click, not an orbit drag
const CLICK_MAX_MS = 600;
const GOAL_MAX_M = 60; // ignore ground hits near the horizon

// float16 -> float32 lookup (65536 entries, built once).
const F16 = (() => {
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    t[h] = e === 0 ? s * 2 ** -14 * (f / 1024) : e === 31 ? (f ? NaN : s * Infinity) : s * 2 ** (e - 15) * (1 + f / 1024);
  }
  return t;
})();

// Height ramp, low to high.
const RAMP = [ // design-ok: 3D scene color (height ramp)
  [0.24, 0.32, 0.72], [0.16, 0.60, 0.72], [0.36, 0.76, 0.44], [0.92, 0.80, 0.30], [0.95, 0.50, 0.25],
];
function ramp(u, out, i) {
  u = Math.min(1, Math.max(0, u)) * (RAMP.length - 1);
  const k = Math.min(RAMP.length - 2, Math.floor(u)), f = u - k, a = RAMP[k], b = RAMP[k + 1];
  out[i] = a[0] + (b[0] - a[0]) * f; out[i + 1] = a[1] + (b[1] - a[1]) * f; out[i + 2] = a[2] + (b[2] - a[2]) * f;
}

function cssColor(name) {
  return new THREE.Color(getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#888888"); // design-ok: 3D scene color fallback
}

export function parseFrame(buf) {
  if (buf.byteLength < HEADER) return null;
  const u8 = new Uint8Array(buf, 0, 8);
  for (let i = 0; i < 8; i++) if (u8[i] !== MAGIC.charCodeAt(i)) return null;
  const dv = new DataView(buf);
  const count = Math.min(dv.getUint32(8, true), MAX_POINTS);
  const ts = dv.getFloat64(12, true);
  if (buf.byteLength < HEADER + count * 6) return null;
  const xyz = new Float32Array(count * 3);
  for (let i = 0; i < count * 3; i++) xyz[i] = F16[dv.getUint16(HEADER + i * 2, true)];
  return { count, ts, xyz };
}

export class LidarView {
  constructor(el) {
    this.el = el;
    this.follow = true;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    el.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(55, 1, 0.05, 500);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.addEventListener("start", () => { this.userMoved = true; });

    // points
    this.geom = new THREE.BufferGeometry();
    this.pos = new Float32Array(MAX_POINTS * 3);
    this.col = new Float32Array(MAX_POINTS * 3);
    this.geom.setAttribute("position", new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    this.geom.setAttribute("color", new THREE.BufferAttribute(this.col, 3).setUsage(THREE.DynamicDrawUsage));
    this.geom.setDrawRange(0, 0);
    this.points = new THREE.Points(this.geom, new THREE.PointsMaterial({ size: 0.06, vertexColors: true, sizeAttenuation: true }));
    this.points.frustumCulled = false;
    this.scene.add(this.points);

    // ground grid on z = 0
    this.grid = null; // built in applyTheme (GridHelper bakes its colours)

    // robot marker: body box plus a heading wedge
    this.robot = new THREE.Group();
    const body = new THREE.Mesh(new THREE.BoxGeometry(0.70, 0.31, 0.20), new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.85 }));
    body.position.z = 0.1;
    const wedgeShape = new THREE.Shape([new THREE.Vector2(0.55, 0), new THREE.Vector2(0.30, 0.14), new THREE.Vector2(0.30, -0.14)]);
    const wedge = new THREE.Mesh(new THREE.ShapeGeometry(wedgeShape), new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }));
    wedge.position.z = 0.21;
    this.robot.add(body, wedge);
    this.robotParts = [body, wedge];
    this.scene.add(this.robot);

    // trail
    this.trailPos = new Float32Array(TRAIL_MAX * 3);
    this.trailN = 0;
    this.trailGeom = new THREE.BufferGeometry();
    this.trailGeom.setAttribute("position", new THREE.BufferAttribute(this.trailPos, 3).setUsage(THREE.DynamicDrawUsage));
    this.trailGeom.setDrawRange(0, 0);
    this.trail = new THREE.Line(this.trailGeom, new THREE.LineBasicMaterial());
    this.trail.frustumCulled = false;
    this.scene.add(this.trail);

    // DimOS: planned path (odom [x, y] list) and goal marker, drawn on the ground
    this.pathPos = new Float32Array(PATH_MAX * 3);
    this.pathGeom = new THREE.BufferGeometry();
    this.pathGeom.setAttribute("position", new THREE.BufferAttribute(this.pathPos, 3).setUsage(THREE.DynamicDrawUsage));
    this.pathGeom.setDrawRange(0, 0);
    this.path = new THREE.Line(this.pathGeom, new THREE.LineBasicMaterial({ depthTest: false, transparent: true }));
    this.path.renderOrder = 2;
    this.path.frustumCulled = false;
    this.scene.add(this.path);
    // WebGL lines are 1 px: dots on the same points keep the plan readable at any zoom
    this.pathDots = new THREE.Points(this.pathGeom, new THREE.PointsMaterial({ size: 0.06, sizeAttenuation: true, depthTest: false, transparent: true }));
    this.pathDots.renderOrder = 2;
    this.pathDots.frustumCulled = false;
    this.scene.add(this.pathDots);
    this.goal = new THREE.Group();
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.16, 0.24, 40), new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, depthTest: false, transparent: true }));
    const pin = new THREE.Mesh(new THREE.CircleGeometry(0.06, 20), new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, depthTest: false, transparent: true }));
    ring.renderOrder = pin.renderOrder = 3;
    this.goal.add(ring, pin);
    this.goal.visible = false;
    this.scene.add(this.goal);
    this.navTone = "";
    this.groundZ = -0.31;
    this.goalXY = null;
    this.pathXY = [];

    // click (no drag) on the view -> ground point in odom; orbit keeps every drag
    this.onGroundClick = null;
    this.goalEnabled = false;
    const cv = this.renderer.domElement;
    let down = null;
    cv.addEventListener("pointerdown", (e) => { down = e.button === 0 && e.isPrimary ? { x: e.clientX, y: e.clientY, t: performance.now() } : null; });
    cv.addEventListener("pointerup", (e) => {
      const d = down; down = null;
      if (!d || !e.isPrimary || Math.hypot(e.clientX - d.x, e.clientY - d.y) > CLICK_SLOP_PX || performance.now() - d.t > CLICK_MAX_MS) return;
      const p = this.groundPoint(e.clientX, e.clientY);
      if (p && this.onGroundClick) this.onGroundClick(p);
    });
    cv.addEventListener("pointercancel", () => { down = null; });

    this.pose = { x: 0, y: 0, z: 0, yaw: 0 };
    this.resetView();
    this.applyTheme();
    new ResizeObserver(() => this.resize()).observe(el);
    this.resize();
    const loop = () => { this.tick(); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  }

  applyTheme() {
    this.scene.background = cssColor("--bg-sunken");
    const strong = cssColor("--border-strong"), hair = cssColor("--border-hairline");
    if (this.grid) { this.scene.remove(this.grid); this.grid.geometry.dispose(); this.grid.material.dispose(); }
    this.grid = new THREE.GridHelper(20, 20, strong, hair);
    this.grid.rotation.x = Math.PI / 2;
    this.scene.add(this.grid);
    const ink = cssColor("--text-primary");
    this.robotParts.forEach((m) => m.material.color.copy(ink));
    this.trail.material.color.copy(cssColor("--text-secondary"));
    this.applyNavColor();
  }

  applyNavColor() {
    // plain ink for the plan; status colour only when it means something (blocked / failed)
    const c = cssColor(this.navTone === "critical" ? "--critical-fg" : this.navTone === "warning" ? "--warning-fg" : "--text-primary");
    this.path.material.color.copy(c);
    this.pathDots.material.color.copy(c);
    this.goal.children.forEach((m) => m.material.color.copy(c));
  }

  setGoalEnabled(on) {
    this.goalEnabled = on;
    this.renderer.domElement.style.cursor = on ? "crosshair" : "";
  }

  // Ground plane (odom z) the clicks hit and the path is drawn on.
  setGroundZ(z) {
    if (!Number.isFinite(z) || Math.abs(z - this.groundZ) < 0.01) return;
    this.groundZ = z;
    this.setNav(this.goalXY, this.pathXY, this.navTone);
  }

  groundPoint(clientX, clientY) {
    const r = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
    const rc = new THREE.Raycaster();
    rc.setFromCamera(ndc, this.camera);
    const hit = rc.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 0, 1), -this.groundZ), new THREE.Vector3());
    if (!hit || hit.distanceTo(this.camera.position) > GOAL_MAX_M) return null;
    return { x: hit.x, y: hit.y };
  }

  // goal {x, y} or null, path [[x, y], ...] (odom), tone "" | "warning" | "critical"
  setNav(goal, path, tone) {
    this.goalXY = goal || null;
    this.pathXY = Array.isArray(path) ? path : [];
    if (tone !== this.navTone) { this.navTone = tone; this.applyNavColor(); }
    const z = this.groundZ + 0.02;
    let n = 0;
    for (const p of this.pathXY) {
      if (n >= PATH_MAX) break;
      if (!Array.isArray(p) || !Number.isFinite(p[0]) || !Number.isFinite(p[1])) continue;
      this.pathPos[n * 3] = p[0]; this.pathPos[n * 3 + 1] = p[1]; this.pathPos[n * 3 + 2] = z;
      n++;
    }
    this.pathGeom.setDrawRange(0, n > 1 ? n : 0);
    this.pathGeom.attributes.position.needsUpdate = true;
    if (this.goalXY && Number.isFinite(this.goalXY.x) && Number.isFinite(this.goalXY.y)) {
      this.goal.position.set(this.goalXY.x, this.goalXY.y, z);
      this.goal.visible = true;
    } else this.goal.visible = false;
  }

  resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  resetView() {
    const p = this.pose;
    this.controls.target.set(p.x, p.y, p.z);
    this.camera.position.set(p.x - 4.5 * Math.cos(p.yaw), p.y - 4.5 * Math.sin(p.yaw), p.z + 3.2);
    this.userMoved = false;
    this.controls.update();
  }

  setFollow(on) { this.follow = on; }

  setPose(pose) {
    if (!pose) return;
    const prev = this.pose;
    const dx = pose.x - prev.x, dy = pose.y - prev.y, dz = pose.z - prev.z;
    this.pose = { ...pose };
    this.robot.position.set(pose.x, pose.y, pose.z - 0.3);
    this.robot.rotation.z = pose.yaw;
    if (this.follow) {
      // move camera and target together so the user's orbit angle is kept
      this.controls.target.x += dx; this.controls.target.y += dy; this.controls.target.z += dz;
      this.camera.position.x += dx; this.camera.position.y += dy; this.camera.position.z += dz;
    }
    const n = this.trailN;
    const lx = n ? this.trailPos[(n - 1) * 3] : Infinity, ly = n ? this.trailPos[(n - 1) * 3 + 1] : Infinity;
    if (Math.hypot(pose.x - lx, pose.y - ly) > 0.05) {
      if (n >= TRAIL_MAX) { this.trailPos.copyWithin(0, 3); this.trailN = TRAIL_MAX - 1; }
      const i = this.trailN * 3;
      this.trailPos[i] = pose.x; this.trailPos[i + 1] = pose.y; this.trailPos[i + 2] = pose.z - 0.28;
      this.trailN++;
      this.trailGeom.setDrawRange(0, this.trailN);
      this.trailGeom.attributes.position.needsUpdate = true;
    }
  }

  setFrame(f) {
    let zmin = Infinity;
    for (let i = 2; i < f.count * 3; i += 3) if (f.xyz[i] < zmin) zmin = f.xyz[i];
    const span = 2.0; // colour range above the lowest point, metres
    this.pos.set(f.xyz);
    for (let i = 0; i < f.count; i++) ramp((f.xyz[i * 3 + 2] - zmin) / span, this.col, i * 3);
    this.geom.setDrawRange(0, f.count);
    this.geom.attributes.position.needsUpdate = true;
    this.geom.attributes.color.needsUpdate = true;
  }

  tick() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
