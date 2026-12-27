"""Checks viewer/edit.js in a real browser: region lock from outside, corners by key, box in the address, hiding, typing in the number fields. edit_check.py SITE OUT SCENE"""
import functools, http.server, json, os, sys, threading, time
from playwright.sync_api import sync_playwright
site, out, sc = sys.argv[1:4]; os.makedirs(out, exist_ok=True); os.makedirs("/tmp/egl", exist_ok=True)
json.dump({"file_format_version": "1.0.0", "ICD": {"library_path": "/usr/lib64-nvidia/libEGL_nvidia.so.0"}}, open("/tmp/egl/10_nvidia.json", "w")); os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/tmp/egl/10_nvidia.json"
class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8772), functools.partial(Quiet, directory=site)); threading.Thread(target=srv.serve_forever, daemon=True).start()
with sync_playwright() as p:
    b = p.chromium.launch(args=["--no-sandbox", "--ignore-gpu-blocklist", "--enable-gpu", "--use-gl=angle", "--use-angle=gl-egl"]); g = b.new_context(viewport={"width": 1280, "height": 800}, locale="zh-TW").new_page()
    g.on("pageerror", lambda e: print("PAGE ERROR", e, flush=True)); g.on("console", lambda m: m.type == "error" and print("CONSOLE", m.text[:300], flush=True)); g.add_init_script("localStorage.setItem('seen','1')")
    def go(q):
        g.goto(f"http://127.0.0.1:8772/index.html?scene={sc}&lang=zh-TW&{q}", wait_until="load", timeout=120000)
        try: g.wait_for_function("document.getElementById('load').className !== ''", timeout=90000)
        except Exception: print("STILL LOADING", q, flush=True)
        g.keyboard.press("Escape"); time.sleep(4)
    def shot(n): time.sleep(2.5); g.screenshot(path=f"{out}/{n}.jpg", type="jpeg", quality=88); print(n, g.evaluate("document.getElementById('cellname').textContent"), g.evaluate("location.search")[:230], flush=True)
    go("at=-110,-15,-1.8,-20,-5"); print("tools hidden without edit=1:", g.evaluate("document.getElementById('editslot').hidden"))
    go("edit=1&at=-104,-15,-1.8,-20,-5"); shot("1_inside")
    g.keyboard.press("l"); g.keyboard.press("1"); g.evaluate("viewerDebug((() => { const c = viewerDebug().cam; return [c[0] + 4, c[1] + 2, c[2] + 5]; })())"); shot("2_locked_one_corner")
    g.keyboard.press("2"); shot("3_box"); g.keyboard.press("x"); shot("4_hidden")
    g.keyboard.press("x"); f = g.locator("#edit input[type=number]"); f.nth(0).fill("-112.5"); f.nth(0).press("Tab"); g.keyboard.type("0"); shot("5_typed")
    q = g.evaluate("location.search")[1:]; go("&".join(x for x in q.split("&") if not x.startswith(("scene", "lang", "at"))) + "&at=-108,-32,6,90,-25"); shot("6_from_outside_locked"); g.keyboard.press("x"); shot("7_from_outside_hidden"); g.keyboard.press("l"); shot("8_unlocked")
