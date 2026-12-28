#!/usr/bin/env python3
"""How the viewer's automatic brightness moves on a short walk. ae_walk.py SITE SCENE,SCENE < stdin: [[name, [u, v, z, heading, pitch], [du, dv] per step, steps], ...]   prints stops of light at every step (path points + live meter)."""
import functools, http.server, json, math, os, sys, threading, time
from playwright.sync_api import sync_playwright
site, scenes, W = sys.argv[1], sys.argv[2].split(","), json.load(sys.stdin); os.makedirs("/tmp/egl", exist_ok=True)
json.dump({"file_format_version": "1.0.0", "ICD": {"library_path": "/usr/lib64-nvidia/libEGL_nvidia.so.0"}}, open("/tmp/egl/10_nvidia.json", "w")); os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/tmp/egl/10_nvidia.json"
class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8781), functools.partial(Quiet, directory=site)); threading.Thread(target=srv.serve_forever, daemon=True).start()
H = "const clock = new THREE.Clock();\n"; T = open(site + "/index.html").read(); assert T.count(H) == 1; open(site + "/index_ae.html", "w").write(T.replace(H, "window.__v = { setPose, ae: () => aeS };\n" + H))
with sync_playwright() as p:
    b = p.chromium.launch(args=["--no-sandbox", "--ignore-gpu-blocklist", "--enable-gpu", "--use-gl=angle", "--use-angle=gl-egl"])
    for sc in scenes:
        g = b.new_page(viewport={"width": 1000, "height": 1027}); g.goto(f"http://127.0.0.1:8781/index_ae.html?scene={sc}&at={','.join(map(str, W[0][1]))}", wait_until="load", timeout=120000)
        g.wait_for_function("window.__v", timeout=60000)
        for n, at, st, k in W:
            R = []
            for i in range(k):
                q = list(at); q[0] += st[0] * (i - (k - 1) / 2); q[1] += st[1] * (i - (k - 1) / 2); g.evaluate("q => window.__v.setPose(q)", q)
                if i == 0:
                    time.sleep(.7)
                    try: g.wait_for_function("document.getElementById('load').className === 'hidden'", timeout=90000)
                    except Exception: print("STILL LOADING")
                    time.sleep(4)
                time.sleep(3.2); R.append(round(2.4 * math.log2(g.evaluate("window.__v.ae()")), 2))
            print(sc, n, R, "| largest step %.2f stops" % max(abs(x - y) for x, y in zip(R, R[1:])), flush=True)
        g.close()
