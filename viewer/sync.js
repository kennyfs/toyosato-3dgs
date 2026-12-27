// The same view in every tab of this browser, to compare models side by side or by switching tabs (menu: "sync").
// Tabs talk over a BroadcastChannel (same browser, same site). Only the tab that the visitor moves sends; the others follow and never
// answer with a pose of their own, so two tabs cannot pull at each other:
//   - a change of the camera is sent only by the focused tab, or one that got input just now (the wheel works without focus);
//   - every pose carries the time it was made; an older one than what a tab already shows is dropped.
// A tab that opens or loads first takes the others' view over instead of sending its start pose. Poses are in the site's common frame
// (getPose / setPose in index.html), so scenes with "to_merged" match although their models have different frames.
const INPUT_MS = 500;

export class TabSync {
  // get(): [pose, fov] or null; set(pose, fov); raw(): numbers that change whenever the camera does; onPeers(n), onChange(on): for the menu
  constructor({ get, set, raw, on = false, onPeers, onChange, focused = () => document.hasFocus(), now = () => Date.now(), channel }) {
    Object.assign(this, { get, set, raw, on, onPeers, onChange, focused, now });
    this.id = Math.random().toString(36).slice(2); this.peers = new Set(); this.stamp = 0; this.last = null; this.input = -Infinity;
    this.ch = channel ?? (typeof BroadcastChannel === "undefined" ? null : new BroadcastChannel("viewer-sync"));
    if (this.ch) this.ch.onmessage = (e) => this.receive(e.data);
    this.post({ t: "hello" });
  }
  post(m) { this.ch?.postMessage({ ...m, id: this.id }); }
  touch() { this.input = this.now(); }
  leave() { this.post({ t: "bye" }); }
  back() { this.peers.clear(); this.onPeers?.(0); this.post({ t: "hello" }); }   // shown again from the browser's cache
  setOn(on) { // by the visitor, in this tab: its view is the one the others take
    this.on = on; this.onChange?.(on);
    if (on) { this.stamp = this.now(); this.last = this.raw(); this.send(); } else this.post({ t: "off" });
  }
  send() { const q = this.on && this.get(); if (q) { this.held = q; this.repeat(); } }
  repeat() { if (this.on && this.held) this.post({ t: "pose", q: this.held, s: this.stamp }); }   // as the leading tab sent it, not as walls corrected it here
  meet(id) { if (!this.peers.has(id)) { this.peers.add(id); this.onPeers?.(this.peers.size); } }
  receive(m) {
    if (m.t === "bye") { this.peers.delete(m.id); this.onPeers?.(this.peers.size); return; }
    this.meet(m.id);
    if (m.t === "hello") { this.post({ t: "here" }); this.repeat(); }
    else if (m.t === "off") { if (this.on) { this.on = false; this.onChange?.(false); } }
    else if (m.t === "pose") {
      if (!this.on) { this.on = true; this.onChange?.(true); }
      if (m.s < this.stamp) return;
      this.stamp = m.s; this.held = this.pending = m.q; this.apply();
    }
  }
  apply() { if (this.pending && this.set(...this.pending)) { this.pending = null; this.last = this.raw(); } } // set: false while no scene is there yet
  // once per frame, after the controls moved the camera
  tick() {
    this.apply();
    const r = this.raw(), moved = this.last && r.some((x, i) => x !== this.last[i]);
    if (!this.last || moved) this.last = r;
    if (moved && this.on && (this.focused() || this.now() - this.input < INPUT_MS)) { this.stamp = this.now(); this.send(); }
  }
}
