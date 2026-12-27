#!/usr/bin/env python3
"""vis.js against Spark: the same poses with every splat drawn by Spark (vis=0, lod=0) and with the visibility lists. vis_check.py SITE OUT REF_SCENE NEW_SCENE [QUERY] [REF_QUERY (default &vis=0&lod=0)] [DPR]
SITE/shots.json = [[name, [u, v, z, heading, pitch]], ...]. Writes OUT/NN_{ref,new}.png and prints PSNR, the splats drawn and the worker's time."""
import functools, http.server, io, json, os, sys, threading, time
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
site, out, ref, new = sys.argv[1:5]; q = sys.argv[5] if len(sys.argv) > 5 else ""; rq = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] else "&vis=0&lod=0"; dpr = float(sys.argv[7]) if len(sys.argv) > 7 else 1; os.makedirs(out, exist_ok=True); os.makedirs("/tmp/egl", exist_ok=True)
json.dump({"file_format_version": "1.0.0", "ICD": {"library_path": "/usr/lib64-nvidia/libEGL_nvidia.so.0"}}, open("/tmp/egl/10_nvidia.json", "w")); os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/tmp/egl/10_nvidia.json"
class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=site)); port = srv.server_address[1]; threading.Thread(target=srv.serve_forever, daemon=True).start(); S = json.load(open(site + "/shots.json")); P = {}
def run(k, scene, extra):
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--no-sandbox", "--ignore-gpu-blocklist", "--enable-gpu", "--use-gl=angle", "--use-angle=gl-egl"]); g = b.new_context(viewport={"width": 1280, "height": 800}, device_scale_factor=dpr).new_page()
        g.on("pageerror", lambda e: print("PAGE ERROR", k, e, flush=True)); g.on("console", lambda m: print("CONSOLE", k, m.text[:400], flush=True) if m.type in ("error", "warning") else None); t = time.time()
        g.goto(f"http://127.0.0.1:{port}/index.html?scene={scene}&hud=0&lang=en&sync=0&at={','.join(map(str, S[0][1]))}{extra}", wait_until="load", timeout=120000)
        g.add_style_tag(content="#hud,#help,#scrim,#lockhint,#status,#load,#tools,#place,.fab,button{visibility:hidden!important}")
        try: g.wait_for_function("document.getElementById('load').className === 'hidden'", timeout=100000)
        except Exception: print("STILL LOADING", k, flush=True)
        print(k, "loaded after", round(time.time() - t, 1), "s", flush=True); R = []
        for i, (n, at) in enumerate(S):
            g.evaluate("(q) => window.viewerPose(q)", at); time.sleep(4.0 if k == "ref" else 3.0); im = Image.open(io.BytesIO(g.screenshot())).convert("RGB"); im.save(f"{out}/{i:02d}_{k}.png"); R.append((np.asarray(im, float), g.evaluate("window.viewerVis?.()")))
        P[k] = R; b.close()
T = [threading.Thread(target=run, args=x) for x in (("ref", ref, rq + ("" if "q=" in rq else "&q=high")), ("new", new, q if "&q=" in q else q + "&q=high"))]
for t in T: t.start()
for t in T: t.join()
for i, (n, at) in enumerate(S):
    a, b = P["ref"][i][0], P["new"][i][0]; e = np.abs(a - b); print(f"{i:02d} {n:24s} PSNR {-10 * np.log10(((a - b) ** 2).mean() / 65025 + 1e-10):5.1f} dB, mean {e.mean():.2f}, 99.9 % {np.percentile(e, 99.9):.0f}, bias {np.round((b - a).mean((0, 1)), 2).tolist()}", P["new"][i][1], flush=True)
