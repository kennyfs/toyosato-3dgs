#!/usr/bin/env python3
"""GPU time of single views, each drawn many times without a pause, for several settings. vis_time.py SITE WxH CASE...   CASE = NAME:QUERY; views from SITE/shots.json"""
import functools, http.server, json, os, sys, threading, time
from playwright.sync_api import sync_playwright
site, size, cases = sys.argv[1], sys.argv[2], sys.argv[3:]; w, h = map(int, size.split("x")); os.makedirs("/tmp/egl", exist_ok=True)
json.dump({"file_format_version": "1.0.0", "ICD": {"library_path": "/usr/lib64-nvidia/libEGL_nvidia.so.0"}}, open("/tmp/egl/10_nvidia.json", "w")); os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/tmp/egl/10_nvidia.json"
class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=site)); port = srv.server_address[1]; threading.Thread(target=srv.serve_forever, daemon=True).start(); S = json.load(open(site + "/shots.json")); print(" " * 22 + "  ".join(n[:12].rjust(12) for n, _ in S), "        mean")
with sync_playwright() as p:
    b = p.chromium.launch(args=["--no-sandbox", "--ignore-gpu-blocklist", "--enable-gpu", "--use-gl=angle", "--use-angle=gl-egl"])
    for c in cases:
        n, q = c.split(":", 1); x = b.new_context(viewport={"width": 1280, "height": 1280 * h // w}); g = x.new_page(); g.on("pageerror", lambda e: print("PAGE ERROR", n, e, flush=True)); g.on("console", lambda m: print("CONSOLE", n, m.text[:300], flush=True) if m.type in ("error", "warning") else None)
        g.goto(f"http://127.0.0.1:{port}/index.html?hud=0&{q}&at={','.join(map(str, S[0][1]))}", wait_until="load", timeout=120000)
        try: g.wait_for_function("document.getElementById('load').className === 'hidden'", timeout=100000)
        except Exception: print("STILL LOADING", n)
        r = []
        for _, at in S: g.evaluate("(q) => window.viewerPose(q)", at); time.sleep(3 if "vis=0" in q else 1); r.append(g.evaluate("([w, h]) => window.viewerTime(30, w, h)", [w, h]))
        print(n.ljust(22) + "  ".join(f"{v:12.1f}" for v in r), f"{sum(r) / len(r):12.1f} ms", flush=True); x.close()
