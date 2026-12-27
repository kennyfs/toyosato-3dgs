"""Looks for sudden changes between neighbouring frames of slow camera moves, and measures speed, for several builds of the site.
jump_check.py OUT NAME=SITE NAME=SITE ...   Every move is played at 30 fps in a real browser and every frame is kept at 480 x 270. The last build also makes the reference: the same
poses one by one, all splats drawn, settled. What counts is how the difference to the reference changes from frame to frame (blocks of 12 x 12 pixels), against the frames around it. Results: table on stdout, OUT/NAME_MOVE_{before,after}.png around the largest one."""
import base64, functools, http.server, json, os, shutil, sys, threading, time
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
out = sys.argv[1]; builds = [a.split("=") for a in sys.argv[2:]]; os.makedirs(out, exist_ok=True); os.makedirs("/tmp/egl", exist_ok=True)
json.dump({"file_format_version": "1.0.0", "ICD": {"library_path": "/usr/lib64-nvidia/libEGL_nvidia.so.0"}}, open("/tmp/egl/10_nvidia.json", "w")); os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/tmp/egl/10_nvidia.json"
W, H, B = 480, 270, 12
MOVES = {   # name: (first pose, next pose at 30 fps, fov, exposure from, to); the pair is in the middle of the move
 "porch": ([-65.451, -12.006, -0.550, 48.677, 4.900], [-65.477, -11.961, -0.530, 48.549, 4.836], 58, None),
 "club": ([-54.090, 9.991, 4.708, 186.431, -6.916], [-54.107, 9.983, 4.704, 186.281, -6.896], 60, None),
 "hall": ([-103.222, -14.600, -1.634, 180.000, 1.013], [-103.250, -14.600, -1.629, 180.000, 0.986], 62, None),
 "corridor2F": ([-42.240, 11.659, 1.391, 0.535, -1.173], [-42.192, 11.660, 1.395, 0.517, -1.206], 60, None),
 "corridor1F": ([-30.0, 12.1, -1.6, 0.0, 0.0], [-30.09, 12.1, -1.6, 0.0, 0.0], 70, None),
 "front": ([-45.0, -8.0, -1.5, 60.0, 5.0], [-45.06, -7.92, -1.5, 59.7, 5.0], 70, None),
 "turn_hall": ([-108.0, -15.0, -1.8, 90.0, 0.0], [-108.0, -15.0, -1.8, 92.0, 0.0], 70, None),
 "ev_club": ([-54.090, 9.991, 4.708, 186.431, -6.916], [-54.090, 9.991, 4.708, 186.431, -6.916], 60, (1.45, 1.55)),
 "ev_hall": ([-103.222, -14.600, -1.634, 180.000, 1.013], [-103.222, -14.600, -1.634, 180.000, 1.013], 62, (2.30, 2.35)),
}
VIEWS = {"hall": [-104, -15, -1.8, 180, -5], "club": [-54, 10, 4.8, 180, -3], "front": [-60, -10, -1.5, 90, 5], "corridor2F": [-42.2, 11.66, 1.39, 0.5, -1.2], "corridor1F": [-30, 12.1, -1.6, 180, 0]}
PLAY = """async ([a, b, fov, ev, n, W, H]) => { const at = (k) => a.map((x, i) => x + (b[i] - x) * (k - n / 2)), E = (k) => { window.viewerEv = ev ? ev[0] + (ev[1] - ev[0]) * Math.max(0, k) / n : 0; }; const raf = () => new Promise((r) => requestAnimationFrame(r));
  viewerFov(fov); E(0); viewerPose(at(0)); await new Promise((r) => setTimeout(r, 3500)); const c = document.createElement("canvas"); c.width = W; c.height = H; const x = c.getContext("2d", { willReadFrequently: true }), g = [...document.querySelectorAll("canvas")].sort((p, q) => q.width * q.height - p.width * p.height)[0], out = []; let late = 0;
  for (let k = 0; k <= n; k++) { E(k); viewerPose(at(k)); const t = performance.now(); let some = false; do { await raf(); x.drawImage(g, 0, 0, W, H); some = true; } while (performance.now() - t < 30); if (performance.now() - t > 60) late++; const d = x.getImageData(0, 0, W, H).data, r = new Uint8Array(W * H * 3); for (let i = 0; i < W * H; i++) { r[3 * i] = d[4 * i]; r[3 * i + 1] = d[4 * i + 1]; r[3 * i + 2] = d[4 * i + 2]; } out.push(r); }
  window.viewerEv = 0; const all = new Uint8Array(out.length * W * H * 3); out.forEach((r, i) => all.set(r, i * W * H * 3)); let s = ""; for (let i = 0; i < all.length; i += 30000) s += String.fromCharCode(...all.subarray(i, i + 30000)); return [btoa(s), late]; }"""
STILL = """async ([a, b, fov, ev, n, W, H]) => { const raf = () => new Promise((r) => requestAnimationFrame(r)); viewerFov(fov); window.viewerEv = ev; window.viewerAll = true; const c = document.createElement("canvas"); c.width = W; c.height = H; const x = c.getContext("2d", { willReadFrequently: true }), g = [...document.querySelectorAll("canvas")].sort((p, q) => q.width * q.height - p.width * p.height)[0], all = new Uint8Array((n + 1) * W * H * 3);
  for (let k = 0; k <= n; k++) { viewerPose(a.map((v, i) => v + (b[i] - v) * (k - n / 2))); if (!k) await new Promise((r) => setTimeout(r, 1500)); let q = 0; for (let j = 0; j < 400 && q < 4; j++) { await raf(); q = viewerVis().idle ? q + 1 : 0; } x.drawImage(g, 0, 0, W, H); viewerPose(a.map((v, i) => v + (b[i] - v) * (k - n / 2))); await raf(); x.drawImage(g, 0, 0, W, H); const d = x.getImageData(0, 0, W, H).data; for (let i = 0; i < W * H; i++) for (let j = 0; j < 3; j++) all[(k * W * H + i) * 3 + j] = d[4 * i + j]; }
  window.viewerAll = false; window.viewerEv = 0; let s = ""; for (let i = 0; i < all.length; i += 30000) s += String.fromCharCode(...all.subarray(i, i + 30000)); return btoa(s); }"""
def patch(src, dst):      # test hooks that the site does not have
    shutil.rmtree(dst, ignore_errors=True); shutil.copytree(src, dst, copy_function=os.link)
    for f, a, b in (("index.html", "window.viewerPose = ", "window.viewerAe = () => aeS; window.viewerFov = (f) => { setFov(f); frames.invalidate(); }; window.viewerPose = "), ("index.html", ".map((p) => p.cell))], away);", ".map((p) => p.cell))], away || !!window.viewerAll);"), ("cells.js", "  if (!aeS) aeS = t;\n", "  if (window.viewerEv) t = aeS = window.viewerEv;\n  if (!aeS) aeS = t;\n")):
        s = open(f"{dst}/{f}").read()
        if s.count(a) != 1: print("no hook", src, f, a[:40]); continue
        os.remove(f"{dst}/{f}"); open(f"{dst}/{f}", "w").write(s.replace(a, b))
class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
def pull(s): return np.frombuffer(base64.b64decode(s), np.uint8).reshape(-1, H, W, 3).astype(np.float32)
def blocks(f): return f[:, :H // B * B, :W // B * B].mean(3).reshape(len(f), H // B, B, W // B, B).mean((2, 4))
F = {}
with sync_playwright() as p:
    for i, (name, site) in enumerate(builds):
        patch(site, f"/content/jc_{name}"); port = 8780 + i + os.getpid() % 100; srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Quiet, directory=f"/content/jc_{name}")); threading.Thread(target=srv.serve_forever, daemon=True).start()
        b = p.chromium.launch(args=["--no-sandbox", "--ignore-gpu-blocklist", "--enable-gpu", "--use-gl=angle", "--use-angle=gl-egl"]); g = b.new_context(viewport={"width": 1280, "height": 720}, locale="zh-TW").new_page()
        g.on("pageerror", lambda e: print("PAGE ERROR", e, flush=True)); g.on("console", lambda m: m.type == "error" and print("CONSOLE", m.text[:300], flush=True)); g.add_init_script("localStorage.setItem('help','1'); localStorage.setItem('panel','0')")
        g.goto(f"http://127.0.0.1:{port}/index.html?pr=1&adapt=0", wait_until="load"); g.wait_for_function("document.getElementById('load').className === 'hidden'", timeout=120000)
        for mv, (a, c, fov, ev) in MOVES.items():
            s, late = g.evaluate(PLAY, [a, c, fov, ev, 60, W, H]); F[name, mv] = (pull(s), late, g.evaluate("viewerAe()"))
        if i == len(builds) - 1:
            for mv, (a, c, fov, ev) in MOVES.items(): F["ref", mv] = pull(g.evaluate(STILL, [a, c, fov, ev[0] if ev else F[name, mv][2], 60, W, H]))
        for v, q in VIEWS.items():
            g.evaluate("viewerFov(60)"); g.evaluate(f"viewerPose({q})"); time.sleep(2.5); s = g.evaluate("viewerVis()"); print(f"{name:6} {v:11} splats {s['n']:8d} order {s['ms']:5.1f} ms, settled {s['idle']}, {g.evaluate('viewerTime(10, 2256, 1504)'):.2f} ms a frame at 2256x1504", flush=True); g.screenshot(path=f"{out}/{name}_view_{v}.png")
        b.close()
for name, _ in builds:
    for mv in MOVES:
        f, late, _ = F[name, mv]; m = blocks(f) - blocks(F["ref", mv]); d = m[1:] - m[:-1]; med = lambda x: np.stack([np.median(x[max(0, t - 4):t + 5], 0) for t in range(len(x))]); e = np.abs(d - med(d)); t = int(e.max((1, 2)).argmax()); w = d.mean((1, 2)); z = np.abs(w - med(w))
        print(f"{name:6} {mv:11} largest jump of a block {e.max():5.1f} levels (frame {t}), blocks over 3: {int((e > 3).sum()):5d}, over 1.5: {int((e > 1.5).sum()):5d} | whole picture {z.max():.2f} | mean difference to the reference {np.abs(f - F['ref', mv]).mean():.2f} | late frames {late}", flush=True)
        for k, q in (("before", t), ("after", t + 1)): Image.fromarray(np.hstack([f[q], F["ref", mv][q]]).astype(np.uint8)).save(f"{out}/{name}_{mv}_{k}.png")
print("JUMP_CHECK_END")
