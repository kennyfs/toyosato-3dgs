#!/usr/bin/env python3
"""The same views of several viewer scenes, one picture each. view_shots.py SITE OUT SCENE,SCENE...   SITE/shots.json = [[name, [u, v, z, heading, pitch]], ...]
Every scene is loaded once, in its own process, and the camera is moved from view to view."""
import functools, http.server, json, os, subprocess, sys, threading, time
from playwright.sync_api import sync_playwright
site, out, scenes = sys.argv[1], sys.argv[2], sys.argv[3].split(","); os.makedirs(out, exist_ok=True); os.makedirs("/tmp/egl", exist_ok=True)
if len(scenes) > 1: sys.exit(max([q.wait() for q in [subprocess.Popen([sys.executable, __file__, site, out, x, str(8771 + i)]) for i, x in enumerate(scenes)]]))
port = int(sys.argv[4]) if len(sys.argv) > 4 else 8771; H = "const clock = new THREE.Clock();\n"; T = open(site + "/index.html").read(); assert T.count(H) == 1; page = f"index_t{port}.html"
open(f"{site}/{page}", "w").write(T.replace(H, "window.__v = { setPose };\n" + H))
json.dump({"file_format_version": "1.0.0", "ICD": {"library_path": "/usr/lib64-nvidia/libEGL_nvidia.so.0"}}, open("/tmp/egl/10_nvidia.json", "w")); os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/tmp/egl/10_nvidia.json"
class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self): self.rfile.read(int(self.headers.get("Content-Length", 0))); self.send_response(204); self.end_headers()
srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Quiet, directory=site)); threading.Thread(target=srv.serve_forever, daemon=True).start(); S = json.load(open(site + "/shots.json"))
with sync_playwright() as p:
    b = p.chromium.launch(args=["--no-sandbox", "--ignore-gpu-blocklist", "--enable-gpu", "--use-gl=angle", "--use-angle=gl-egl"])
    for sc in scenes:
        c = b.new_context(viewport={"width": 1280, "height": 800}, locale="zh-TW"); g = c.new_page(); g.on("pageerror", lambda e: print("PAGE ERROR", sc, e, flush=True)); R = []; g.on("request", lambda q: R.append(q.url.split("/")[-1].split("?")[0]) if ".sog" in q.url else None)
        for i, (n, at) in enumerate(S):
            R.clear(); t = time.time()
            if i == 0:
                g.goto(f"http://127.0.0.1:{port}/{page}?scene={sc}&at={','.join(map(str, at))}", wait_until="load", timeout=120000)
                g.add_style_tag(content="#hud,#help,#scrim,#lockhint,#status,#load,#tools,.fab,button{visibility:hidden!important}")
            else: g.evaluate("q => window.__v.setPose(q)", at); time.sleep(.7)
            try: g.wait_for_function("document.getElementById('load').className === 'hidden'", timeout=90000)      # everything this place needs is there
            except Exception: print("STILL LOADING", sc, n, flush=True)
            time.sleep(3.5)      # brightness and fades settle
            if i == 0: g.keyboard.press("Escape")
            g.screenshot(path=f"{out}/{i:02d}_{sc}.jpg", type="jpeg", quality=88); print(sc, n, round(time.time() - t), "s", " ".join(R), flush=True)
        c.close()
