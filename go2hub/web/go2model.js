// Go2 3D model for the cockpit: loads /web/models/go2/go2.glb (built by models/build_go2.py) and
// poses its legs from LowState joint angles. Scene is z-up (MuJoCo frame), so the GLB's y-up
// wrapper rotation is dropped. Minimal GLB reader for exactly what build_go2.py writes
// (float32 POSITION/NORMAL, uint16/uint32 indices, PBR factors): no GLTFLoader vendoring.
import * as THREE from "three";

const URL_GLB = "/web/models/go2/go2.glb";
const URL_RIG = "/web/models/go2/rig.json";
// Joint low-pass: time constant = half the interval between joint updates (lf/lowstate is 1 Hz on the dog,
// sim 10 Hz), clamped. Keeps 1 Hz updates from snapping without lagging fast ones.
const TAU_MIN_S = 0.05, TAU_MAX_S = 0.5;
const LEG_M = 0.213, FOOT_R = 0.022; // thigh and calf length, foot sphere radius (Menagerie go2.xml)

const CTYPE = { 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array };
const NCOMP = { SCALAR: 1, VEC3: 3 };

function parseGlb(buf) {
  const dv = new DataView(buf);
  if (dv.getUint32(0, true) !== 0x46546c67) throw new Error("not a GLB");
  const jlen = dv.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, jlen)));
  const binOff = 20 + jlen + 8;
  const acc = (i) => {
    const a = json.accessors[i], v = json.bufferViews[a.bufferView];
    const T = CTYPE[a.componentType];
    return new T(buf, binOff + (v.byteOffset || 0), a.count * NCOMP[a.type]);
  };
  return { json, acc };
}

// Returns { root, setJoints(q|null), update(dt) }. root's origin = Go2 base frame (trunk centre).
export async function loadGo2() {
  const [gb, rig] = await Promise.all([
    fetch(URL_GLB).then((r) => { if (!r.ok) throw new Error(`go2.glb ${r.status}`); return r.arrayBuffer(); }),
    fetch(URL_RIG).then((r) => r.json()),
  ]);
  const { json, acc } = parseGlb(gb);
  const mats = json.materials.map((m) => {
    const p = m.pbrMetallicRoughness || {};
    const c = p.baseColorFactor || [1, 1, 1, 1];
    const mat = new THREE.MeshStandardMaterial({ metalness: p.metallicFactor ?? 0, roughness: p.roughnessFactor ?? 0.6 });
    mat.color.setRGB(c[0], c[1], c[2], THREE.LinearSRGBColorSpace);
    mat.name = m.name;
    return mat;
  });
  const nodes = json.nodes.map((n) => {
    const o = new THREE.Group();
    o.name = n.name;
    if (n.translation) o.position.fromArray(n.translation);
    if (n.rotation) o.quaternion.fromArray(n.rotation);
    if (n.mesh !== undefined) {
      for (const pr of json.meshes[n.mesh].primitives) {
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(acc(pr.attributes.POSITION), 3));
        g.setAttribute("normal", new THREE.BufferAttribute(acc(pr.attributes.NORMAL), 3));
        g.setIndex(new THREE.BufferAttribute(acc(pr.indices), 1));
        g.computeBoundingSphere();
        o.add(new THREE.Mesh(g, mats[pr.material]));
      }
    }
    return o;
  });
  json.nodes.forEach((n, i) => (n.children || []).forEach((c) => nodes[i].add(nodes[c])));
  const base = nodes.find((o) => o.name === "base");
  base.position.set(0, 0, 0);
  const root = new THREE.Group();
  root.name = "go2";
  root.add(base);

  // joint i (LowState motor order) -> node, rest quaternion, local axis
  const byName = Object.fromEntries(nodes.map((o) => [o.name, o]));
  const axisOf = Object.fromEntries(rig.bodies.map((b) => [b.name, b.axis]));
  const joints = rig.joint_order.map((name) => {
    const o = byName[rig.joint_body[name]];
    return { o, rest: o.quaternion.clone(), axis: new THREE.Vector3().fromArray(axisOf[o.name]) };
  });
  const stand = Float32Array.from(rig.poses.stand.q);
  const cur = Float32Array.from(stand), target = Float32Array.from(stand);
  const tmp = new THREE.Quaternion();
  let tau = TAU_MIN_S, lastChange = 0, standH = NaN;

  // no joint data: legs straight under the hips, knees bent so the feet sit body_height below the base
  function standFor(h) {
    if (!Number.isFinite(h) || h < 0.1 || h > 0.45) h = rig.poses.stand.base_z;
    if (Math.abs(h - standH) < 0.002) return;
    standH = h;
    const t = Math.acos(Math.min(1, Math.max(0.3, (h - FOOT_R) / (2 * LEG_M))));
    for (let i = 0; i < 12; i += 3) { stand[i] = 0; stand[i + 1] = t; stand[i + 2] = -2 * t; }
  }

  function apply() {
    for (let i = 0; i < joints.length; i++) {
      const j = joints[i];
      j.o.quaternion.copy(j.rest).multiply(tmp.setFromAxisAngle(j.axis, cur[i]));
    }
  }
  apply();

  return {
    root,
    rig,
    standBaseZ: rig.poses.stand.base_z,
    // q: 12 radians in rig.joint_order, or null -> stand pose for bodyHeight (m, base above feet)
    setJoints(q, bodyHeight, snap = false) {
      let ok = Array.isArray(q) && q.length === joints.length;
      for (let i = 0; ok && i < q.length; i++) ok = Number.isFinite(q[i]);
      if (!ok) { standFor(bodyHeight); q = stand; }
      let changed = false;
      for (let i = 0; i < 12; i++) if (target[i] !== q[i]) { changed = true; break; }
      if (changed) {
        const now = performance.now() / 1000;
        if (lastChange) tau = Math.min(TAU_MAX_S, Math.max(TAU_MIN_S, (now - lastChange) / 2));
        lastChange = now;
        target.set(q);
      }
      if (snap) { cur.set(target); apply(); }
    },
    update(dt) {
      const k = 1 - Math.exp(-Math.min(0.2, Math.max(0, dt)) / tau);
      let moved = false;
      for (let i = 0; i < cur.length; i++) {
        const d = target[i] - cur[i];
        if (Math.abs(d) > 1e-4) { cur[i] += d * k; moved = true; }
      }
      if (moved) apply();
    },
  };
}
