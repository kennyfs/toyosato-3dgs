"""Checks the region lock ("lockCell", key L, ?cell=) with the new renderer in a real browser: switch, key, address, view from outside, unlock, phone. lock_check.py SITE OUT"""
import functools, http.server, json, os, sys, threading, time
from playwright.sync_api import sync_playwright
site, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); os.makedirs("/tmp/egl", exist_ok=True)
json.dump({"file_format_version": "1.0.0", "ICD": {"library_path": "/usr/lib64-nvidia/libEGL_nvidia.so.0"}}, open("/tmp/egl/10_nvidia.json", "w")); os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/tmp/egl/10_nvidia.json"
class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8773), functools.partial(Quiet, directory=site)); threading.Thread(target=srv.serve_forever, daemon=True).start()
def ok(name, c, more=""): print("ok  " if c else "FAIL", name, more, flush=True)
with sync_playwright() as p:
    b = p.chromium.launch(args=["--no-sandbox", "--ignore-gpu-blocklist", "--enable-gpu", "--use-gl=angle", "--use-angle=gl-egl"])
    def page(**k):
        g = b.new_context(**k).new_page(); g.on("pageerror", lambda e: ok("no page error", False, str(e))); g.on("console", lambda m: m.type == "error" and ok("no console error", False, m.text[:300])); g.add_init_script("localStorage.setItem('help','1'); localStorage.setItem('panel','0')"); return g
    def go(g, q):
        g.goto(f"http://127.0.0.1:8773/index.html?{q}", wait_until="load", timeout=120000)
        try: g.wait_for_function("document.getElementById('load').className !== ''", timeout=120000)
        except Exception: ok("loaded", False, q)
        time.sleep(3)
    def shot(g, n): time.sleep(2.5); g.screenshot(path=f"{out}/{n}.jpg", type="jpeg", quality=88); s = g.evaluate("viewerVis()"); print("    ", n, g.evaluate("document.getElementById('cellname').textContent"), s, flush=True); return s
    text = "document.getElementById('cellname').textContent"; addr = "location.search"
    g = page(viewport={"width": 1280, "height": 800}, locale="zh-TW")
    go(g, "lang=zh-TW&at=-104,-15,-1.8,180,-5"); ok("new renderer", bool(g.evaluate("viewerVis()"))); ok("no scene list", g.evaluate("document.getElementById('scenerow').hidden")); a = shot(g, "1_inside")
    g.keyboard.press("l"); time.sleep(.5); ok("L locks", g.evaluate(text).endswith("鎖定") and "cell=2" in g.evaluate(addr), g.evaluate(addr)); same = shot(g, "2_locked_inside"); ok("inside, the lock changes nothing drawn", same["n"] == a["n"], f"{a['n']} {same['n']}")
    for n, at in (("3_library_from_outside", "-108,-34,6,90,-20"), ("4_library_from_above", "-109,-15,14,0,-80")): g.evaluate(f"viewerPose([{at}])"); s = shot(g, n); ok(n + " draws more than the lists", s["n"] > 0, str(s))
    print("     ms a frame, library from above", g.evaluate("viewerTime(10, 1280, 800)")); g.keyboard.press("l"); time.sleep(.5); ok("L unlocks", "鎖定" not in g.evaluate(text) and "cell=" not in g.evaluate(addr), g.evaluate(text)); shot(g, "5_unlocked")
    go(g, "lang=zh-TW&cell=1&at=-45,-22,9,90,-25"); ok("?cell=1 opens locked", g.evaluate(text).endswith("鎖定") and g.evaluate("document.getElementById('celllock').checked")); shot(g, "6_main_from_outside"); print("     ms a frame, main building from outside", g.evaluate("viewerTime(10, 1280, 800)"))
    g.evaluate("viewerPose([-60, 9, 4.8, 0, 0])"); shot(g, "7_main_inside")
    go(g, "lang=zh-TW&cell=0&at=-45,8,1.5,0,0"); shot(g, "8_outdoors_from_inside_building"); go(g, "lang=ja&edit=1&at=-104,-15,-1.8,180,-5"); ok("edit=1 falls back to Spark", not g.evaluate("viewerVis()")); g.keyboard.press("l"); time.sleep(.5); ok("lock works with Spark", g.evaluate(text).endswith("固定中"), g.evaluate(text)); shot(g, "9_edit")
    for lang in ("zh-TW", "ja", "en"): go(g, f"lang={lang}&at=-104,-15,-1.8,180,-5"); g.keyboard.press("h"); g.keyboard.press("l"); shot(g, f"a_menu_{lang}"); g.keyboard.press("h"); g.keyboard.press("?"); shot(g, f"b_help_{lang}"); g.keyboard.press("Escape")
    m = page(**{**p.devices["Pixel 7"], "locale": "zh-TW"}); go(m, "lang=zh-TW&at=-104,-15,-1.8,180,-5"); m.locator("#toggle").tap(); time.sleep(1); m.locator("#celllockrow").scroll_into_view_if_needed(); shot(m, "c_phone_menu"); m.locator("#celllockrow").tap(); ok("phone: the switch locks", "cell=2" in m.evaluate(addr)); shot(m, "d_phone_locked")
    b.close()
print("LOCK_CHECK_END")
