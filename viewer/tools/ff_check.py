#!/usr/bin/env python3
"""The viewer in a real Firefox, compared with Chromium: does every place show its splats? Needs a GPU, Firefox, geckodriver, selenium,
playwright with Chromium, numpy and Pillow (colab/ff_check.sh installs them on a Colab VM).

  python ff_check.py SITE OUT [--only NAME,...] [--poses N] [--query "&vis=0"] [--par 2]

SITE is a viewer folder (scripts/viewer_build.sh). Each case below is one Firefox with its own settings; "uniforms" and "nofloat" imitate the
limits of phones. A case passes when the page finishes loading, logs no error and every picture is close to Chromium's.
OUT gets NAME_POSE.png, sheet.jpg (rows: places, columns: Chromium, then the cases) and log.txt."""
import argparse, atexit, functools, http.server, io, json, os, re, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image, ImageDraw

POSES = [["front", [-53.0, -1.5, -1.95, 90, 0]], ["hall 1F", [-53.0, 8.3, -1.95, 90, 0]], ["corridor 1F", [-4.19, 7.63, -1.66, 4.23, -4.0]], ["window 2F", [-70.0, 12.0, 1.8, -90, 0]], ["library 1F", [-110.72, -11.14, -1.85, -112.2, -4.0]], ["library 2F", [-113.77, -17.33, 0.86, -55.37, -4.0]]]
# Runs before the page's own script. The page is served with it, so it also works without WebDriver BiDi.
LOG = """window.__log = []; for (const k of ["error", "warn"]) { const f = console[k].bind(console); console[k] = (...a) => { window.__log.push(k + ": " + a.map((x) => x?.stack ?? String(x)).join(" ").slice(0, 700)); f(...a); }; }
addEventListener("error", (e) => window.__log.push("error: " + (e.error?.stack ?? e.message))); addEventListener("unhandledrejection", (e) => window.__log.push("error: rejected " + (e.reason?.stack ?? e.reason)));
"""
# A driver with room for N uniform vectors fails to link a shader that needs more. The count is what the shader declares, as the drivers of Adreno GPUs do it.
UNIFORMS = """{ const N = %d, P = WebGL2RenderingContext.prototype, src = new WeakMap(), sh = new WeakMap(), bad = new WeakMap(), get = P.getParameter, link = P.linkProgram, stat = P.getProgramParameter, info = P.getProgramInfoLog, att = P.attachShader, ss = P.shaderSource;
P.shaderSource = function (o, s) { src.set(o, s); return ss.call(this, o, s); }; P.attachShader = function (p, o) { (sh.get(p) ?? sh.set(p, []).get(p)).push(o); return att.call(this, p, o); };
P.getParameter = function (k) { return k === 0x8DFD ? N : get.call(this, k); };
const size = { mat4: 4, mat3: 3, mat2: 2 }, count = (s) => { let n = 0; for (const m of s.matchAll(/uniform\\s+(?:(?:high|medium|low)p\\s+)?(\\w+)\\s+([^;{]+);/g)) if (!/sampler/.test(m[1])) for (const v of m[2].split(",")) n += (size[m[1]] ?? 1) * (+(v.match(/\\[(\\d+)\\]/)?.[1]) || 1); return n; };
P.linkProgram = function (p) { for (const o of sh.get(p) ?? []) if (this.getShaderParameter(o, this.SHADER_TYPE) === this.FRAGMENT_SHADER) { const n = count(src.get(o) ?? ""); if (n > N) bad.set(p, `too many fragment uniforms: ${n} > ${N}`); } return link.call(this, p); };
P.getProgramParameter = function (p, k) { return bad.has(p) && k === this.LINK_STATUS ? false : stat.call(this, p, k); }; P.getProgramInfoLog = function (p) { return bad.get(p) ?? info.call(this, p); }; }
"""
NOFLOAT = """{ const P = WebGL2RenderingContext.prototype, g = P.getExtension; P.getExtension = function (n) { return /color_buffer|float_blend/.test(n) ? null : g.call(this, n); }; P.getSupportedExtensions = ((f) => function () { return f.call(this).filter((n) => !/color_buffer|float_blend/.test(n)); })(P.getSupportedExtensions); }
"""
# Pass 1 of vis.js runs without an error and draws nothing.
SILENT = """{ const P = WebGL2RenderingContext.prototype, src = new WeakMap(), has = new WeakSet(), ss = P.shaderSource, at = P.attachShader, use = P.useProgram, da = P.drawArrays; let mute = false;
P.shaderSource = function (o, s) { src.set(o, s); return ss.call(this, o, s); }; P.attachShader = function (p, o) { if (/uvec4 NONE/.test(src.get(o))) has.add(p); return at.call(this, p, o); };
P.useProgram = function (p) { mute = !!p && has.has(p); return use.call(this, p); }; P.drawArrays = function (...a) { if (!mute) return da.apply(this, a); }; }
"""
CASES = {      # name: (Firefox settings, script in front of the page's, query, text that the loading box has to show instead of a scene)
    "default": ({}, "", ""),
    "touch": ({}, "", "&joy=1"),
    "touch private": ({"browser.privatebrowsing.autostart": True}, "", "&joy=1"),
    "uniforms": ({}, UNIFORMS % 256, "&joy=1"),
    "nofloat": ({}, NOFLOAT, "&joy=1"),
    "silent": ({}, SILENT, "&joy=1"),
    "resist": ({"privacy.resistFingerprinting": True, "privacy.spoof_english": 1}, "", "", "WebGL 2"),
    "no webgl": ({"webgl.disabled": True}, "", "", "WebGL 2"),
}
W, H = 640, 360


class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        m = re.search(r"[?&]inject=(\w+)", self.path)
        if not m: return super().do_GET()
        s = open(os.path.join(self.directory, "index.html")).read(); b = s.replace("<script type=\"importmap\">", f"<script>{LOG}{INJECT[m[1]]}</script>\n<script type=\"importmap\">", 1).encode(); assert len(b) > len(s.encode())
        self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


def picture(d, before):      # drawing in software takes seconds: a picture counts when it no longer changes and is not the last place's
    old = None
    for _ in range(14):
        time.sleep(1.5); im = Image.open(io.BytesIO(d.get_screenshot_as_png())).convert("RGB").resize((W, H)); a = np.asarray(im, float)
        if old is not None and np.abs(a - old).mean() < .3 and (before is None or np.abs(a - np.asarray(before, float)).mean() > 2): break
        old = a
    else: d.stuck.append(d.execute_script("const a = window.viewerDebug?.(); return JSON.stringify([window.viewerVis?.(), a?.cam, document.hidden, Math.round(performance.now())])"))
    return im


SCREENS = {}; LOCK = threading.Lock()
def screen(name):      # a virtual screen for every Firefox: a window that another one covers stops drawing
    with LOCK:
        if name not in SCREENS:
            n = 99 + len(SCREENS); SCREENS[name] = f":{n}"; x = subprocess.Popen(["Xvfb", f":{n}", "-screen", "0", "1400x1000x24"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); atexit.register(x.terminate); time.sleep(1.5)
    return SCREENS[name]


def firefox(name, prefs, url, poses):
    from selenium import webdriver
    from selenium.webdriver.firefox.service import Service
    o = webdriver.FirefoxOptions(); env = {**os.environ, "DISPLAY": screen("shared" if A.share else name), "MOZ_DISABLE_CONTENT_SANDBOX": "1", "LIBGL_ALWAYS_SOFTWARE": "1"}      # headless Firefox gets no WebGL on a machine without a screen
    if A.firefox: o.binary_location = A.firefox
    for k, v in {"webgl.force-enabled": True, "webgl.enable-debug-renderer-info": True, "webgl.out-of-process": True, "layout.css.devPixelsPerPx": "1.0", "devtools.console.stdout.content": True, "webgl.max-warnings-per-context": 40, "gfx.x11-egl.force-enabled": True, "privacy.window.maxInnerWidth": 4000, **prefs}.items(): o.set_preference(k, v)
    log = f"{A.out}/{name.replace(' ', '_')}_gecko.log"; 
    for k in range(3):      # the start itself fails now and then
        try: d = webdriver.Firefox(options=o, service=Service(env=env, log_output=log)); break
        except Exception:
            if k == 2: raise
    d.set_script_timeout(60); d.stuck = []; shots = {}
    try:
        d.set_window_size(W, H + 100); iw, ih = d.execute_script("return [innerWidth, innerHeight]"); d.set_window_size(2 * W - iw, 2 * H + 100 - ih)
        t = time.time(); d.set_page_load_timeout(120); d.get(url); done = False
        while time.time() - t < A.wait and not done:
            time.sleep(.5); done = d.execute_script("return document.getElementById('load').className === 'hidden'")
            if d.execute_script("return window.__log.some((l) => l.startsWith('error'))") and time.time() - t > 25: break
        r = {"loaded": round(time.time() - t, 1) if done else None, "box": d.execute_script("return document.getElementById('loadtxt').textContent + ' ' + document.getElementById('loadmb').textContent")}
        r["gl"] = d.execute_script("const c = document.createElement('canvas').getContext('webgl2'); if (!c) return 'no webgl2'; const x = c.getExtension('WEBGL_debug_renderer_info'); return [c.getParameter(x ? x.UNMASKED_RENDERER_WEBGL : c.RENDERER), 'uniforms', c.getParameter(c.MAX_FRAGMENT_UNIFORM_VECTORS), 'texture', c.getParameter(c.MAX_TEXTURE_SIZE)].join(' ')")
        d.execute_script("const s = document.createElement('style'); s.textContent = 'body > :not(canvas), button{visibility:hidden!important}'; document.head.append(s);")
        for n, at in poses:
            before = shots[last] if (last := next(reversed(shots), None)) else None; d.execute_script("window.viewerPose?.(arguments[0])", at)
            shots[n] = picture(d, before) if done else Image.open(io.BytesIO(d.get_screenshot_as_png())).convert("RGB").resize((W, H)); r["vis"] = d.execute_script("return JSON.stringify(window.viewerVis?.() ?? null)")
        r["log"] = d.execute_script("return window.__log") + [f"stuck: {q}" for q in d.stuck]
    finally: d.quit()
    r["gecko"] = sorted({l.strip()[:300] for l in open(log, errors="replace") if re.search("WebGL|visworker|Error", l) and "Marionette" not in l})[:12]
    return r, shots


def chromium(url, poses):
    from playwright.sync_api import sync_playwright
    lib = next((q for q in ("/usr/lib64-nvidia", "/usr/lib/x86_64-linux-gnu") if os.path.exists(q + "/libEGL_nvidia.so.0")), None); env = dict(os.environ); env.pop("DISPLAY", None)
    if lib: os.makedirs("/tmp/egl", exist_ok=True); json.dump({"file_format_version": "1.0.0", "ICD": {"library_path": lib + "/libEGL_nvidia.so.0"}}, open("/tmp/egl/10_nvidia.json", "w")); env["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/tmp/egl/10_nvidia.json"
    with sync_playwright() as p:
        b = p.chromium.launch(env=env, args=["--no-sandbox", "--ignore-gpu-blocklist", "--enable-gpu", "--use-gl=angle", "--use-angle=gl-egl"]); g = b.new_page(viewport={"width": W, "height": H}); t = time.time(); shots = {}
        g.goto(url, timeout=120000); g.wait_for_function("document.getElementById('load').className === 'hidden'", timeout=A.wait * 1000); r = {"loaded": round(time.time() - t, 1)}
        g.add_style_tag(content="body > :not(canvas), button{visibility:hidden!important}")
        for n, at in poses: g.evaluate("(q) => window.viewerPose(q)", at); time.sleep(3); shots[n] = Image.open(io.BytesIO(g.screenshot())).convert("RGB")
        r["vis"] = g.evaluate("JSON.stringify(window.viewerVis?.() ?? null)"); r["log"] = g.evaluate("window.__log"); b.close()
    return r, shots


ap = argparse.ArgumentParser(); ap.add_argument("site"); ap.add_argument("out"); ap.add_argument("--only", default=",".join(CASES)); ap.add_argument("--poses", type=int, default=len(POSES)); ap.add_argument("--query", default=""); ap.add_argument("--at", default="", help="places instead of the first ones above: NAME:u,v,z,heading,pitch;...")
ap.add_argument("--par", type=int, default=2); ap.add_argument("--share", action="store_true", help="all windows on one virtual screen"); ap.add_argument("--wait", type=int, default=120); ap.add_argument("--firefox", default="/content/firefox/firefox" if os.path.exists("/content/firefox/firefox") else ""); ap.add_argument("--min", type=float, default=28.0, help="PSNR against Chromium (dB) that a picture needs"); A = ap.parse_args()
os.makedirs(A.out, exist_ok=True); poses = [[q.split(":")[0], [float(x) for x in q.split(":")[1].split(",")]] for q in A.at.split(";")] if A.at else POSES[:A.poses]; names = [n for n in A.only.split(",") if n]; INJECT = {"none": "", **{re.sub(r"\W", "_", n): CASES[n][1] for n in names}}
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=A.site)); threading.Thread(target=srv.serve_forever, daemon=True).start()
url = lambda key, q: f"http://127.0.0.1:{srv.server_port}/index.html?inject={key}&hud=0&lang=en&sync=0&pr=1&at={','.join(map(str, poses[0][1]))}{A.query}{q}"


def one(n):
    try: return firefox(n, CASES[n][0], url(re.sub(r"\W", "_", n), CASES[n][2]), poses)
    except Exception as e: return {"loaded": None, "log": [f"error: {type(e).__name__} {str(e)[:500]}"]}, {}


R = {"chromium": chromium(url("none", ""), poses)}      # alone: beside Firefox drawing in software its pictures time out
with ThreadPoolExecutor(A.par) as ex: R.update(zip(names, ex.map(one, names)))
bad = []; print("chromium", json.dumps(R["chromium"][0]))
for n in names:
    r, s = R[n]; p = {}
    for q, _ in poses:
        if q in s:      # at equal brightness: in software the automatic exposure takes longer to arrive than the test waits
            a, b = np.asarray(R["chromium"][1][q], float), np.asarray(s[q], float); k = min(1.6, max(.6, (a * b).sum() / ((b * b).sum() + 1))); p[q] = round(float(-10 * np.log10(((a - np.clip(k * b, 0, 255)) ** 2).mean() / 65025 + 1e-10)), 1)
    errs = [l for l in r.get("log") or [] if l.startswith("error")]; good = CASES[n][3] in (r.get("box") or "") if len(CASES[n]) > 3 else bool(r["loaded"]) and not errs and len(p) == len(poses) and min(p.values()) >= A.min
    r["drawn by"] = "vis.js" if (r.get("vis") or "null") not in ("null", "false") else "Spark"; print("ok  " if good else "FAIL", n, "|", r["drawn by"], "| loaded", r["loaded"], "| PSNR to Chromium", p, "|", r.get("gl"), r.get("size"), "|", r.get("vis"), "|", r.get("box"))
    for l in (r.get("log") or [])[:6]: print("      page:", l[:500].replace("\n", " / "))
    for l in (r.get("gecko") or [])[:6]: print("      gecko:", l)
    if not good: bad.append(n)
w, h = 480, 270; sheet = Image.new("RGB", (w * (len(names) + 1), h * len(poses)), (90, 0, 90)); D = ImageDraw.Draw(sheet)
for i, n in enumerate(["chromium", *names]):
    for j, (q, _) in enumerate(poses):
        if q in R[n][1]: R[n][1][q].save(f"{A.out}/{n.replace(' ', '_')}_{q.replace(' ', '_')}.png"); sheet.paste(R[n][1][q].resize((w, h), Image.LANCZOS), (i * w, j * h))
        D.text((i * w + 6, j * h + 5), f"{n} | {q}", fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
sheet.save(f"{A.out}/sheet.jpg", quality=88); print("failed:", ", ".join(bad) or "none"); sys.exit(bool(bad))
