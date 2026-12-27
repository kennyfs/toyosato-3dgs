#!/usr/bin/env python3
"""The viewer's own bench (?bench=) for several settings, one after the other. vis_bench.py SITE OUT.json CASE...   CASE = NAME:desktop|phone:QUERY"""
import functools, http.server, json, os, sys, threading, time
from playwright.sync_api import sync_playwright
site, out, cases = sys.argv[1], sys.argv[2], sys.argv[3:]; os.makedirs("/tmp/egl", exist_ok=True)
json.dump({"file_format_version": "1.0.0", "ICD": {"library_path": "/usr/lib64-nvidia/libEGL_nvidia.so.0"}}, open("/tmp/egl/10_nvidia.json", "w")); os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/tmp/egl/10_nvidia.json"
class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self): self.rfile.read(int(self.headers.get("Content-Length", 0))); self.send_response(204); self.end_headers()
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=site)); port = srv.server_address[1]; threading.Thread(target=srv.serve_forever, daemon=True).start(); R = {}
VP = {"desktop": dict(viewport={"width": 1504, "height": 1002}, device_scale_factor=1.5), "phone": dict(viewport={"width": 412, "height": 915}, device_scale_factor=2.625, has_touch=True, is_mobile=True)}
with sync_playwright() as p:
    b = p.chromium.launch(args=["--no-sandbox", "--ignore-gpu-blocklist", "--enable-gpu", "--use-gl=angle", "--use-angle=gl-egl"])
    for c in cases:
        n, dev, q = c.split(":", 2); x = b.new_context(**VP[dev]); g = x.new_page(); g.on("pageerror", lambda e: print("PAGE ERROR", n, e, flush=True)); t = time.time()
        g.goto(f"http://127.0.0.1:{port}/index.html?hud=0&bench={n}&{q}", wait_until="load", timeout=120000); r = None
        try: g.wait_for_function("window.viewerBench", timeout=150000); r = g.evaluate("window.viewerBench")
        except Exception as e: print(n, "NO RESULT", str(e)[:100], flush=True)
        x.close()
        if not r: continue
        R[n] = r; print(n, r["gpu"][:60], "canvas", r["canvas"], f"{time.time() - t:.0f} s", flush=True)
        for f in r["phases"]: print("   ", f["name"], {k: f.get(k) for k in ("renderFps", "dtP50", "dtP95", "dtMax", "cpuMs", "gpuMs", "splats", "mpx")}, {k: (v["n"], v["avg"], v["max"]) for k, v in f["steps"].items()}, flush=True)
json.dump(R, open(out, "w"))
