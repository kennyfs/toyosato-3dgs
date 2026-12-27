// Tools for the owner, only with ?edit=1 (texts in Chinese only): mark a box in the
// building's axes (u, v along the walls, z up; merged-frame metres, as in ?at=). A corner is the camera's own position. The box is in the
// address (?box=u0,u1,v0,v1,z0,z1), so the link says it all; "hide" drops the splats whose centre is inside, a preview of deleting them.
import * as THREE from "three";
import { SplatEdit, SplatEditSdf } from "@sparkjsdev/spark";

const CSS = `#edit { display:grid; gap:10px; } #edit .nums { display:grid; grid-template-columns:auto 1fr 1fr; gap:6px 8px; align-items:center; font-weight:700; }
  #edit input[type=number] { box-sizing:border-box; width:100%; height:36px; padding:0 8px; border:2px solid var(--line); border-radius:10px; background:var(--board-2); color:inherit; font:inherit; }`;
const fmt = (b) => b.map((x) => x.toFixed(2)).join(",");

export class EditTools {
  // pose(): the camera in building axes or null; frame(): Matrix4, building axes -> viewer; save(): writes params to the address
  constructor({ slot, scene, frames, params, pose, frame, save }) {
    Object.assign(this, { scene, frames, params, pose, frame, save }); this.p = [null, null]; this.hide = false;
    document.head.append(Object.assign(document.createElement("style"), { textContent: CSS }));
    slot.innerHTML = `<div id="edit"><div><div class="cap">框選</div><div class="group"><button id="ed1" type="button">角 1 (1)</button><button id="ed2" type="button">角 2 (2)</button></div></div>
      <div class="nums">${["u", "v", "z"].map((a, i) => `<span>${a}</span>${[0, 1].map((k) => `<input type="number" step="0.05" data-i="${2 * i + k}" aria-label="${a} ${k ? "max" : "min"}" autocomplete="off">`).join("")}`).join("")}</div>
      <label class="switch"><span>隱藏框內 (X)</span><input id="edhide" type="checkbox" role="switch" autocomplete="off"></label>
      <div class="group"><button id="edcopy" type="button">複製連結</button><button id="edclear" type="button">清除框</button></div></div>`;
    const $ = (id) => slot.querySelector("#" + id);
    this.nums = [...slot.querySelectorAll("input[type=number]")]; this.ui = { hide: $("edhide"), copy: $("edcopy") };
    slot.addEventListener("keydown", (e) => { if (e.target.type === "number") e.stopPropagation(); });   // digits are typed there, not commands
    this.ui.hide.onchange = () => this.setHide(this.ui.hide.checked);
    $("ed1").onclick = () => this.corner(0); $("ed2").onclick = () => this.corner(1); $("edclear").onclick = () => { this.p = [null, null]; this.setHide(false); this.store(); };
    this.ui.copy.onclick = () => { this.save(); navigator.clipboard?.writeText(location.href).then(() => { this.ui.copy.textContent = "已複製"; setTimeout(() => { this.ui.copy.textContent = "複製連結"; }, 1200); }, () => {}); };
    for (const n of this.nums) n.onchange = () => { const b = this.nums.map((q) => parseFloat(q.value)); if (b.every(Number.isFinite)) { this.p = [[b[0], b[2], b[4]], [b[1], b[3], b[5]]]; this.store(); } };

    const mat = (o) => ({ color: 0xff00ff, transparent: true, depthTest: false, depthWrite: false, toneMapped: false, ...o });
    this.fill = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshBasicMaterial(mat({ opacity: 0.1, side: THREE.DoubleSide })));
    this.edges = new THREE.LineSegments(new THREE.EdgesGeometry(this.fill.geometry), new THREE.LineBasicMaterial(mat({}))); this.box = new THREE.Group().add(this.fill, this.edges);
    for (const o of [this.fill, this.edges]) { o.renderOrder = 10; o.frustumCulled = false; }   // after the splats
    this.box.visible = false; scene.add(this.box);
    this.sdf = new SplatEditSdf({ type: "box", opacity: 0 }); this.edit = new SplatEdit({ sdfs: [this.sdf] }); this.edit.add(this.sdf);

    const b = (params.get("box") ?? "").split(",").map(Number);
    if (b.length === 6 && b.every(Number.isFinite)) this.p = [[b[0], b[2], b[4]], [b[1], b[3], b[5]]];
  }
  setHide(on) { this.hide = on; this.ui.hide.checked = on; this.shown = null; this.frames.invalidate(); }
  corner(i) { const q = this.pose(); if (q) { this.p[i] = q.slice(0, 3).map((x) => +x.toFixed(2)); this.store(); } }
  bounds() {   // with one corner set, the box follows the camera
    const [a, b] = this.p; if (!a && !b) return null;
    const q = a && b ? null : this.pose()?.slice(0, 3); if (!(a && b) && !q) return null;
    const m = a ?? q, n = b ?? q; return [0, 1, 2].flatMap((i) => [Math.min(m[i], n[i]), Math.max(m[i], n[i])]);
  }
  store() {
    const b = this.p[0] && this.p[1] && this.bounds();
    if (b) this.params.set("box", fmt(b)); else this.params.delete("box");
    this.save(); this.shown = null; this.frames.invalidate();
  }
  key(e) {
    if (e.code === "Digit1") this.corner(0); else if (e.code === "Digit2") this.corner(1); else if (e.code === "KeyX") this.setHide(!this.hide); else return false;
    return true;
  }
  tick() {   // every tick; does something only when the box changed
    const b = this.bounds(), M = b && this.frame(), key = M ? fmt(b) + this.hide : "";
    if (key === this.shown) return;
    this.shown = key; this.box.visible = !!key; this.nums.forEach((n, i) => { if (n !== document.activeElement) n.value = b ? b[i].toFixed(2) : ""; });
    if (key) {
      const s = [0, 2, 4].map((i) => Math.max(b[i + 1] - b[i], 0.01)), c = new THREE.Vector3(...[0, 2, 4].map((i) => (b[i] + b[i + 1]) / 2)).applyMatrix4(M), q = new THREE.Quaternion().setFromRotationMatrix(M);
      this.box.position.copy(c); this.box.quaternion.copy(q); this.box.scale.set(...s);
      this.sdf.position.copy(c); this.sdf.quaternion.copy(q); this.sdf.scale.set(...s.map((x) => x / 2));   // Spark takes half sizes
    }
    const on = !!key && this.hide; if (on && !this.edit.parent) this.scene.add(this.edit); else if (!on && this.edit.parent) this.scene.remove(this.edit);
    this.fill.visible = !on; this.frames.invalidate();
  }
}
