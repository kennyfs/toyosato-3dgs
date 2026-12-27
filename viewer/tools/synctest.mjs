// node viewer/tools/synctest.mjs: sync.js with fake tabs. Three tabs, one moves: the others follow, nobody answers, no loop.
import { TabSync } from "../sync.js"; import assert from "node:assert";
let T = 1000; const bus = new Set(); let sent = 0, focus = null;
const channel = () => { const c = { postMessage: (m) => { sent++; for (const o of bus) if (o !== c) queueMicrotask(() => o.onmessage?.({ data: structuredClone(m) })); } }; bus.add(c); return c; };
const flush = () => new Promise((r) => setTimeout(r, 0));
const tab = (name, on = false, ready = true) => { const t = { name, p: [name.charCodeAt(0)], fov: 60, ready, n: 0 }; t.s = new TabSync({ on, channel: channel(), now: () => T, focused: () => focus === t, get: () => (t.ready ? [[...t.p], t.fov] : null), set: (q, f) => { if (!t.ready) return false; t.p = [...q]; t.p[0] += t.push ?? 0; t.fov = f; return true; }, raw: () => [...t.p, t.fov], onPeers: (n) => { t.n = n; } }); return t; };
const frame = async (...ts) => { T += 16; for (const t of ts) t.s.tick(); await flush(); };
const a = tab("a"), b = tab("b"); await flush(); assert.equal(a.n, 1); assert.equal(b.n, 1);
focus = a; await frame(a, b); a.p = [5]; await frame(a, b); assert.equal(b.p[0], 98, "off: no following");
a.s.setOn(true); await flush(); assert.ok(b.s.on); assert.equal(b.p[0], 5);
a.p = [6]; a.fov = 30; await frame(a, b); assert.deepEqual([b.p[0], b.fov], [6, 30]);
let n = sent; for (let i = 0; i < 20; i++) await frame(a, b); assert.equal(sent, n, "standing still sends nothing");
b.push = .1; a.p = [7]; await frame(a, b); n = sent; for (let i = 0; i < 20; i++) await frame(a, b); assert.equal(a.p[0], 7); assert.equal(sent, n, "a follower that corrects itself (walls) does not answer"); b.push = 0;
const c = tab("c", true, false); focus = c; await flush(); await frame(a, b, c); c.ready = true; await frame(a, b, c); assert.equal(c.p[0], 7, "a new focused tab takes the view over"); assert.equal(a.p[0], 7);
b.p = [8]; focus = b; await frame(a, b, c); assert.equal(a.p[0], 8); assert.equal(c.p[0], 8);
focus = b; a.s.touch(); a.fov = 40; await frame(a, b, c); assert.equal(b.fov, 40, "wheel without focus");
c.s.receive({ t: "pose", q: [[1], 60], s: 1, id: "old" }); assert.equal(c.p[0], 8, "old pose dropped");
c.s.setOn(false); await flush(); assert.ok(!a.s.on && !b.s.on); a.s.leave(); await flush(); assert.equal(b.n, 1 );
console.log("sync ok,", sent, "messages");
