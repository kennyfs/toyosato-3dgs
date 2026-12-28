#!/usr/bin/env python3
"""Does the viewer's picture change brightness by itself? flicker_test.py SITE SCENE[?QUERY],... < stdin: [[name, [u, v, z, heading, pitch], [du, dv], metres per second], ...]
At every place: walks along [du, dv] and back for 4 s, stands still for 5 s. Every drawn frame gives the mean of the picture and the brightness factor. Printed, in stops of light:
"stop": change of the picture in the 1 s after standing still; "still": largest difference over the last 3 s; also what of it the brightness factor explains; frames per second while walking. Console errors are shown."""
import functools, http.server, json, os, sys, threading, time
from playwright.sync_api import sync_playwright
site, scenes, W = sys.argv[1], sys.argv[2].split(","), json.load(sys.stdin); port = int(sys.argv[3]) if len(sys.argv) > 3 else 8791; os.makedirs("/tmp/egl", exist_ok=True)
json.dump({"file_format_version": "1.0.0", "ICD": {"library_path": "/usr/lib64-nvidia/libEGL_nvidia.so.0"}}, open("/tmp/egl/10_nvidia.json", "w")); os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/tmp/egl/10_nvidia.json"
class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Quiet, directory=site)); threading.Thread(target=srv.serve_forever, daemon=True).start()
T = open(site + "/index.html").read(); H, D = "const clock = new THREE.Clock();\n", "  finishFrame(aeOn);\n"; assert T.count(H) == 1 and T.count(D) == 1
SAMPLE = """  if (window.__rec) { const gl = renderer.getContext(), w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, px = window.__px?.length === w * h * 4 ? window.__px : (window.__px = new Uint8Array(w * h * 4)); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
    let s = 0, n = 0; for (let i = 0; i < px.length; i += 4 * 37) { const v = (px[i] + px[i + 1] + px[i + 2]) / 765; s += v ** 2.2; n++; } window.__rec.push([performance.now(), Math.log2(s / n + 1e-6), 2.4 * Math.log2(aeS)]); }
"""
page = f"index_f{port}.html"; open(f"{site}/{page}", "w").write(T.replace(H, "window.__v = { setPose, vis: () => vis?.on ? vis.stats : null };\n" + H).replace(D, D + SAMPLE))
RUN = """async ([q, d, speed]) => { const R = window.__rec = [], t0 = performance.now(), at = (s) => { const p = [...q]; p[0] += d[0] * s; p[1] += d[1] * s; window.__v.setPose(p); };
  await new Promise((ok) => { const f = () => { const t = (performance.now() - t0) / 1000; if (t > 4) return ok(); at(speed * 2 / Math.PI * Math.sin(Math.PI * t)); requestAnimationFrame(f); }; f(); });
  at(0); const stop = performance.now(); await new Promise((ok) => setTimeout(ok, 5000)); window.__rec = null; return { R, stop }; }"""
with sync_playwright() as p:
    b = p.chromium.launch(args=["--no-sandbox", "--ignore-gpu-blocklist", "--enable-gpu", "--use-gl=angle", "--use-angle=gl-egl"])
    for spec in scenes:
        sc, _, extra = spec.partition("?"); g = b.new_page(viewport={"width": 1280, "height": 800}); g.on("console", lambda m: m.type in ("error", "warning") and print("   console", sc, m.text[:300], flush=True)); g.on("pageerror", lambda e: print("   PAGE ERROR", sc, e, flush=True))
        g.goto(f"http://127.0.0.1:{port}/{page}?scene={sc}&at={','.join(map(str, W[0][1]))}" + ("&" + extra if extra else ""), wait_until="load", timeout=120000); g.wait_for_function("window.__v", timeout=60000)
        for i, (n, at, d, v) in enumerate(W):
            g.evaluate("q => window.__v.setPose(q)", at); time.sleep(.7)
            try: g.wait_for_function("document.getElementById('load').className === 'hidden'", timeout=90000)
            except Exception: print("STILL LOADING")
            if i == 0: g.keyboard.press("Escape")
            time.sleep(3); o = g.evaluate(RUN, [at, d, v]); R, s = o["R"], o["stop"]; walk = [r for r in R if r[0] < s]; last = walk[-1]; near = [r for r in R if s <= r[0] < s + 1000]; still = [r for r in R if r[0] > s + 2000]
            k = lambda L, c: max(x[c] for x in L) - min(x[c] for x in L) if L else 0
            print(f"{spec:18s} {n:12s} walking {len(walk) / 4:3.0f} frames/s, picture varies {k(walk, 1):.2f} | after stopping {(near[-1][1] - last[1]) if near else 0:+.2f} (factor {(near[-1][2] - last[2]) if near else 0:+.2f}) | still {k(still, 1):.2f} (factor {k(still, 2):.2f}), {len(still)} frames | {g.evaluate('window.__v.vis()')}", flush=True)
        g.close()
