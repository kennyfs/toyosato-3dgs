#!/usr/bin/env python3
"""What the viewer shows while the camera moves: frames grabbed right after they were drawn. vis_move.py SITE OUT SCENE [QUERY]
Writes OUT/door.jpg (walking in at 3 m/s and out again) and OUT/turn.jpg (turning 270 degrees a second), read left to right."""
import base64, functools, http.server, io, json, os, sys, threading, time
from PIL import Image
from playwright.sync_api import sync_playwright
site, out, scene = sys.argv[1:4]; q = sys.argv[4] if len(sys.argv) > 4 else ""; os.makedirs(out, exist_ok=True); os.makedirs("/tmp/egl", exist_ok=True)
json.dump({"file_format_version": "1.0.0", "ICD": {"library_path": "/usr/lib64-nvidia/libEGL_nvidia.so.0"}}, open("/tmp/egl/10_nvidia.json", "w")); os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/tmp/egl/10_nvidia.json"
class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=site)); port = srv.server_address[1]; threading.Thread(target=srv.serve_forever, daemon=True).start()
JS = """([f, secs, every]) => new Promise((done) => { const pose = new Function("t", "return " + f), c = document.querySelector("canvas"), out = []; let t0 = 0, n = 0, last = 0, gaps = [];
  const go = (now) => { t0 ||= now; const t = (now - t0) / 1000; if (n && n % every === 0) { const s = document.createElement("canvas"); s.width = 480; s.height = 300; s.getContext("2d").drawImage(c, 0, 0, 480, 300); out.push([t, s.toDataURL("image/jpeg", .85)]); }
    if (last) gaps.push(now - last); last = now; n++; if (t > secs) return done([out, n, Math.max(...gaps)]); window.viewerPose(pose(t)); requestAnimationFrame(go); }; requestAnimationFrame(go); })"""
with sync_playwright() as p:
    b = p.chromium.launch(args=["--no-sandbox", "--ignore-gpu-blocklist", "--enable-gpu", "--use-gl=angle", "--use-angle=gl-egl"]); g = b.new_context(viewport={"width": 1280, "height": 800}).new_page(); g.on("pageerror", lambda e: print("PAGE ERROR", e, flush=True)); g.on("console", lambda m: print("CONSOLE", m.text[:300], flush=True) if m.type == "error" else None)
    g.goto(f"http://127.0.0.1:{port}/index.html?scene={scene}&hud=0&sync=0&at=-53.5,-1,-1.6,90,0{q}", wait_until="load", timeout=120000); t = time.time(); g.wait_for_function("document.getElementById('load').className === 'hidden'", timeout=100000); print("all loaded", round(time.time() - t, 1), "s"); time.sleep(1)
    for name, f, s, k in (("door", "[-53.5, t < 3 ? -1 + 3 * t : 8 - 3 * (t - 3), -1.6, 90, 0]", 6, 24), ("turn", "[-53.5, 13, 5, 270 * t, 0]", 2, 8), ("smooth", "[-53.5, t < 3 ? -1 + 3 * t : 8 - 3 * (t - 3), -1.6, 90 + 40 * Math.sin(t), 0]", 6, 99999)):
        g.evaluate("(q) => window.viewerPose(q)", [-53.5, -1, -1.6, 90, 0] if name != "turn" else [-53.5, 13, 5, 0, 0]); time.sleep(1.5); r, n, gap = g.evaluate(JS, [f, s, k]); print(name, n, "ticks, longest gap", round(gap), "ms", [round(x[0], 2) for x in r], flush=True)
        if not r: continue
        I = [Image.open(io.BytesIO(base64.b64decode(x[1].split(",")[1]))) for x in r]; W = 5; m = Image.new("RGB", (480 * W, 300 * -(-len(I) // W))); [m.paste(x, (480 * (i % W), 300 * (i // W))) for i, x in enumerate(I)]; m.save(f"{out}/{name}.jpg", quality=88)
    b.close()
