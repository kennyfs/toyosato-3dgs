// Desktop controls: flying with one hand on the keyboard and one on the mouse.
//   W A S D         move horizontally relative to where you look (pitch does not change height)
//   Space / Shift   up / down
//   tap a move key twice and hold it   speed up; it lasts while any movement key is held, also through a change of direction
//   arrow keys      turn the view (a trackpad cannot turn it while another finger presses a key)
//   click the view  lock the mouse (Pointer Lock): moving the mouse looks around; Esc releases it
//   F               fullscreen
// Without pointer lock (unsupported or refused) dragging with the left button looks around instead.
// Keys pressed together with Ctrl, Alt or Cmd belong to the browser. (Ctrl used to be the speed key, and Ctrl+W closed the tab.)
import * as THREE from "three";

const WASD = new Set(["KeyW", "KeyA", "KeyS", "KeyD"]);
const MOVE = new Set([...WASD, "Space", "ShiftLeft", "ShiftRight"]);
const LOOK = { ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };   // yaw, pitch
const TAP_MS = 320;        // two presses of the same key within this time are a double tap
const RETAP_MS = 220;      // so is letting go of a held key and pressing it again this fast: no need to stop first
const GRACE_MS = 200;      // the fast speed survives this long without a movement key, so a change of direction keeps it
const RAMP_S = 0.12;       // time constant of the change of speed; it also keeps short taps for small corrections slow
const LOOK_DEG_S = 80;     // turning speed of the arrow keys

// Is this key press meant for the focused control (a menu's letters, Space on a button, arrows on a slider)?
export function forControl(e) {
  const el = e.target;
  if (!el?.matches) return false;
  if (el.matches("select, textarea, input:not([type=range]):not([type=radio]):not([type=checkbox])")) return true;
  if (el.matches("input")) return e.code === "Space" || e.code in LOOK;
  return el.matches("button, a, summary") && e.code === "Space";
}

// Which movement keys are held, and whether they were double-tapped. Times are the events' own timestamps: a frame that
// blocks the page delays the handlers, and measuring in them would miss or invent double taps.
export class MoveKeys {
  constructor() { this.held = new Set(); this.clear(); }
  clear() { this.held.clear(); this.fast = false; this.tap = { code: "", down: -Infinity, up: -Infinity }; this.idle = -Infinity; }
  down(code, t) {
    this.expire(t);
    if (WASD.has(code)) {
      const l = this.tap;
      if (l.code === code && (t - l.down < TAP_MS || t - l.up < RETAP_MS)) this.fast = true;
      this.tap = { code, down: t, up: -Infinity };
    }
    this.held.add(code);
  }
  up(code, t) {
    if (!this.held.delete(code)) return;
    if (this.tap.code === code) this.tap.up = t;
    if (!this.held.size) this.idle = t;
  }
  expire(t) { if (this.fast && !this.held.size && t - this.idle > GRACE_MS) this.fast = false; return this.fast; }
  axis(plus, minus) { const h = this.held; return (plus.some((k) => h.has(k)) ? 1 : 0) - (minus.some((k) => h.has(k)) ? 1 : 0); }
}

export class FlyControls {
  constructor({ canvas, getSpeed, sprint = 3, sensitivity = 0.0022, onLockChange, blocked } = {}) {
    this.canvas = canvas;
    this.getSpeed = getSpeed ?? (() => 1.5);
    this.sprint = sprint; this.boost = 1;
    this.sens = sensitivity;
    this.keys = new MoveKeys(); this.look = new Set();
    this.dx = 0; this.dy = 0;            // accumulated mouse movement since the last update
    this.zoom = 1;                        // set by the page: >1 when zoomed in, so the view turns proportionally slower
    this.dragging = false;
    this._e = new THREE.Euler(0, 0, 0, "YXZ");
    this._f = new THREE.Vector3(); this._r = new THREE.Vector3();

    addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey || forControl(e) || blocked?.()) return;
      if (e.code === "KeyF" && !e.repeat) { this.toggleFullscreen(); return; }
      if (e.code in LOOK) { e.preventDefault(); this.look.add(e.code); return; }
      if (!MOVE.has(e.code)) return;
      e.preventDefault();                 // Space would scroll
      if (!e.repeat) this.keys.down(e.code, e.timeStamp);
    });
    addEventListener("keyup", (e) => {
      if (e.key === "Meta") this.release();   // macOS sends no keyup for keys let go while Cmd is down
      this.look.delete(e.code); this.keys.up(e.code, e.timeStamp);
    });
    addEventListener("blur", () => this.release());

    canvas.addEventListener("click", () => { if (!this.locked) this.lock(); });
    const sync = () => { if (!this.locked) this.release(); onLockChange?.(this.locked); };
    document.addEventListener("pointerlockchange", sync);
    // Leaving the page (a mouse's back button, then forward) ends the pointer lock without a pointerlockchange event
    // when the browser keeps the page in its back/forward cache. A cached "locked" flag then stayed true on return: the
    // free cursor still turned the view, a click did not lock again and Esc had nothing to release. So "locked" asks the
    // document (a getter below), and a page shown again, or hidden, starts over with no keys held and no drag.
    addEventListener("pageshow", () => { this.dragging = false; this.dx = this.dy = 0; sync(); });
    addEventListener("pagehide", () => { this.dragging = false; this.release(); });
    document.addEventListener("pointerlockerror", () => onLockChange?.(false));
    document.addEventListener("mousemove", (e) => {
      if (this.locked || this.dragging) { this.dx += e.movementX; this.dy += e.movementY; }
    });
    canvas.addEventListener("mousedown", (e) => { if (e.button === 0 && !this.locked) this.dragging = true; });
    addEventListener("mouseup", () => { this.dragging = false; });
  }

  release() { this.keys.clear(); this.look.clear(); }

  get active() { return this.dragging || this.look.size > 0 || this.keys.held.size > 0; }

  get locked() { return !!this.canvas && document.pointerLockElement === this.canvas; }

  lock() {
    const el = this.canvas;
    if (!el.requestPointerLock) return;
    try {
      // raw input (no OS acceleration) where supported; fall back to the plain call
      const p = el.requestPointerLock({ unadjustedMovement: true });
      p?.catch?.(() => el.requestPointerLock());
    } catch { el.requestPointerLock(); }
  }

  toggleFullscreen() {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen?.().catch(() => {});
  }

  // Call once per frame; dt in seconds. World up is +Y (the splat mesh is levelled).
  update(camera, dt) {
    dt = Math.min(dt, 0.1);
    let yaw = -this.dx * this.sens, pitch = -this.dy * this.sens;
    this.dx = this.dy = 0;
    for (const k of this.look) { const r = THREE.MathUtils.degToRad(LOOK_DEG_S) * dt; yaw += LOOK[k][0] * r; pitch += LOOK[k][1] * r; }
    if (yaw || pitch) {
      const e = this._e.setFromQuaternion(camera.quaternion, "YXZ");
      e.y += yaw / this.zoom;
      e.x = THREE.MathUtils.clamp(e.x + pitch / this.zoom, -1.55, 1.55);
      e.z = 0;
      camera.quaternion.setFromEuler(e);
    }
    const k = this.keys, fast = k.expire(performance.now());
    const fwd = k.axis(["KeyW"], ["KeyS"]), right = k.axis(["KeyD"], ["KeyA"]), up = k.axis(["Space"], ["ShiftLeft", "ShiftRight"]);
    if (!fwd && !right && !up) { if (!fast) this.boost = 1; return; }
    this.boost += ((fast ? this.sprint : 1) - this.boost) * (1 - Math.exp(-dt / RAMP_S));
    const a = this._e.setFromQuaternion(camera.quaternion, "YXZ").y;
    this._f.set(-Math.sin(a), 0, -Math.cos(a));      // horizontal forward: height changes only with Space / Shift
    this._r.set(Math.cos(a), 0, -Math.sin(a));
    const h = Math.hypot(fwd, right) || 1;            // no faster on diagonals
    const v = this.getSpeed() * this.boost * dt;
    camera.position.addScaledVector(this._f, (fwd / h) * v).addScaledVector(this._r, (right / h) * v);
    camera.position.y += up * v;
  }
}
