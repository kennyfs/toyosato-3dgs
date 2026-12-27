#!/usr/bin/env python3
"""Browser check of the viewer: interface, controls, view cells, picture and memory. Needs a GPU, Playwright with Chromium,
numpy and Pillow. Not for a workstation without a GPU.

  python ui_check.py SITE OUT [--scene ID] [--plain ID] [--only desktop,phone,cells,picture,bench]

SITE is a viewer folder (scripts/viewer_build.sh), which is then served on localhost, or a URL. Each line of the result is
"ok" or "FAIL" with what was checked; the screenshots in OUT are for the eye (what to look at: SHOTS below).
--scene: a scene with view cells (default: the first one that has them); --plain: one without (default: the first one).
"""
import argparse, functools, http.server, json, os, sys, threading, time
from playwright.sync_api import sync_playwright

SHOTS = """What to look at in the screenshots
 d1_help         desktop, first visit: key picture (yellow WASD, Shift, Space), two tables, a big yellow button; nothing cut off
 d2_menu         panel top right, every row visible without scrolling at 1280x720, yellow = the chosen button; loading card or finished view
 d3_menu_ja/_en  the same in Japanese and English: no text cut off or broken into three lines
 d4_closed       two joined buttons top right, name of the area top left, nothing else
 d5_locked       mouse locked: neither panel nor buttons
 d6_help_ja/_en  help in the other languages
 p1_help         phone, first visit: sheet with the two halves of the screen, up/down buttons, two rows, yellow button
 p2_view         phone: two buttons top right, area top left, up/down buttons bottom right; hints of the halves only on later visits
 p3_sheet        bottom sheet with handle and x; the view above it is dimmed
 p4_drag         the sheet follows the finger half way down
 p5_stick        move stick under the finger, on the left
 p6_land         phone on its side: sheet in two columns
 c*_N            each area shortly after the jump into it and later: no hole, no flash, brightness settles
 a_*             the same view with one switch changed; *_diff is the difference times 8. buf8 against default: pink and green
                 speckle on plain walls only with buf8 (and phone, whose default it is); buf10 should look like default; no banding on smooth walls"""

HOOK = """window.__v = { setPose, getPose, cell: () => cellNow, st: () => parts.map((q) => [q.cell, q.state, q.fade, q.n]), ae: () => aeS };\n"""
ANCHOR = "const clock = new THREE.Clock();\n"
# On a Colab VM the browser finds the NVIDIA driver only through this file.
LIB = next((d for d in ("/usr/lib64-nvidia", "/usr/lib/x86_64-linux-gnu") if os.path.exists(d + "/libEGL_nvidia.so.0")), None)
if LIB:
    os.makedirs("/tmp/egl", exist_ok=True); json.dump({"file_format_version": "1.0.0", "ICD": {"library_path": LIB + "/libEGL_nvidia.so.0"}}, open("/tmp/egl/10_nvidia.json", "w"))
    os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/tmp/egl/10_nvidia.json"
GPU = ["--no-sandbox", "--ignore-gpu-blocklist", "--enable-gpu", "--use-gl=angle", "--use-angle=gl-egl"]

ap = argparse.ArgumentParser(); ap.add_argument("site"); ap.add_argument("out"); ap.add_argument("--scene"); ap.add_argument("--plain")
ap.add_argument("--only", default="desktop,phone,cells,picture,bench"); ap.add_argument("--port", type=int, default=8767); A = ap.parse_args()
os.makedirs(A.out, exist_ok=True); fails = []


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self): self.rfile.read(int(self.headers.get("Content-Length", 0))); self.send_response(204); self.end_headers()


if "://" in A.site: BASE = A.site.rstrip("/") + "/"
else:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", A.port), functools.partial(Quiet, directory=A.site))
    threading.Thread(target=srv.serve_forever, daemon=True).start(); BASE = f"http://127.0.0.1:{A.port}/"


def check(name, good, info=""):
    print("ok  " if good else "FAIL", name, info, flush=True)
    if not good: fails.append(name)


def page(b, phone=False, seen=True, land=False, block_storage=False):
    w, h = ((915, 412) if land else (412, 915)) if phone else (1280, 720)
    ctx = b.new_context(viewport={"width": w, "height": h}, has_touch=phone, is_mobile=phone, device_scale_factor=2.625 if phone else 1, locale="zh-TW")
    ctx.add_init_script("window.__raf = 0; const r0 = window.requestAnimationFrame.bind(window); window.requestAnimationFrame = (f) => { window.__raf++; return r0(f); };")
    if seen: ctx.add_init_script("try { localStorage.setItem('help', '1'); } catch {}")
    if block_storage: ctx.add_init_script("Object.defineProperty(window, 'localStorage', { get() { throw new Error('blocked'); } });")
    p = ctx.new_page(); p.errs = []; p.warn = []; p.ext = []
    p.on("console", lambda m: {"error": p.errs, "warning": p.warn}.get(m.type, []).append(m.text[:200]))
    p.on("pageerror", lambda e: p.errs.append(f"[pageerror] {str(e)[:300]}"))
    p.on("request", lambda r: p.ext.append(r.url) if not r.url.startswith((BASE, "blob:", "data:")) else None)
    def hook(route):
        r = route.fetch(); s = r.text()
        if s.count(ANCHOR) != 1: check("test hook anchor occurs once", False)
        route.fulfill(response=r, body=s.replace(ANCHOR, HOOK + ANCHOR))
    p.route(lambda u: u.split("?")[0] in (BASE, BASE + "index.html"), hook)
    return p


def go(p, q): p.goto(f"{BASE}index.html?{q}", wait_until="load"); p.wait_for_function("window.viewerDebug", timeout=60000)
def loaded(p, sec=240):
    t = time.time()
    try: p.wait_for_function("document.getElementById('load').classList.contains('hidden')", timeout=sec * 1000)
    except Exception: check("scene loads", False, f"not after {sec} s: " + p.evaluate("document.getElementById('loadtxt').textContent")); return
    print(f"     loaded in {time.time() - t:.0f} s", flush=True)
def shot(p, name): p.screenshot(path=f"{A.out}/{name}.png", timeout=90000)
def cam(p): return p.evaluate("window.viewerDebug().cam")
def dist(a, b): return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5
def opened(p, sel="#hud"): return p.evaluate("(s) => { const e = document.querySelector(s); return s === '#help' ? e.open : e.classList.contains('open'); }", sel)
def finish(p, name):
    for t in dict.fromkeys(p.warn): print("     warning:", t)
    check(f"{name}: no console errors", not p.errs, "\n       ".join(p.errs[:6])); check(f"{name}: no request to another host", not p.ext, str(p.ext[:3])); p.context.close()
def under(p, x, y): return p.evaluate("([x, y]) => document.elementFromPoint(x, y)?.tagName + '.' + (document.elementFromPoint(x, y)?.className || '')", [x, y])
def text_fits(p, name):
    bad = p.evaluate("""() => [...document.querySelectorAll('#hud .seg span, #hud .group > button, #helpgo, #hud h1, #hud .cap, #helpbody dt, #helpbody dd')]
      .filter((e) => e.offsetParent && (e.scrollWidth > e.clientWidth + 1 || e.scrollHeight > e.clientHeight + 2)).map((e) => e.textContent.slice(0, 40))""")
    check(f"{name}: no text cut off", not bad, str(bad))


class Touch:
    def __init__(s, p): s.c = p.context.new_cdp_session(p); s.p = p
    def ev(s, kind, pts): s.c.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [{"x": x, "y": y, "id": i} for i, (x, y) in enumerate(pts)]})
    def drag(s, a, b, ms, hold=None):
        s.ev("touchStart", [a]); n = max(3, ms // 16)
        for i in range(1, n + 1): s.ev("touchMove", [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n)]); time.sleep(ms / n / 1000)
        if hold: hold()
        s.ev("touchEnd", [])


def desktop(b):
    p = page(b, seen=False); go(p, f"scene={PLAIN}")
    check("first visit: help opens by itself", opened(p, "#help")); time.sleep(1); shot(p, "d1_help"); text_fits(p, "help zh")
    c0 = cam(p); p.keyboard.down("w"); time.sleep(0.4); p.keyboard.up("w"); check("keys do not fly while help is open", dist(c0, cam(p)) < 1e-6)
    p.click("#helpgo"); time.sleep(0.6); check("start button closes help", not opened(p, "#help")); check("menu is open on a desktop", opened(p))
    loaded(p); time.sleep(1); shot(p, "d2_menu"); text_fits(p, "menu zh")
    check("menu needs no scrolling at 1280x720", p.evaluate("(() => { const e = document.getElementById('hudbody'); return e.scrollHeight <= e.clientHeight + 1; })()"))
    for l in ("ja", "en"):
        p.click(f"#lang label:has(input[value='{l}'])"); time.sleep(0.4); shot(p, f"d3_menu_{l}"); text_fits(p, f"menu {l}")
        p.click("#help2"); time.sleep(0.6); shot(p, f"d6_help_{l}"); text_fits(p, f"help {l}"); p.keyboard.press("Escape"); time.sleep(0.4)
    p.click("#lang label:has(input[value='zh-TW'])")
    check("no control keeps the focus after a click", p.evaluate("document.activeElement === document.body"), p.evaluate("document.activeElement.outerHTML.slice(0, 80)"))
    a = p.evaluate("document.getElementById('routev').textContent"); p.click("#next"); check("next capture point", p.evaluate("document.getElementById('routev').textContent") != a)
    p.keyboard.press("BracketLeft"); check("[ goes back", p.evaluate("document.getElementById('routev').textContent") == a)
    p.click("#close"); time.sleep(0.6); check("x closes the menu", not opened(p)); shot(p, "d4_closed"); check("the view is free after closing", under(p, 1100, 300).startswith("CANVAS"), under(p, 1100, 300))
    p.keyboard.press("h"); time.sleep(0.5); check("H opens the menu", opened(p)); p.keyboard.press("h"); time.sleep(0.4); check("H closes the menu", not opened(p))
    p.keyboard.press("Shift+Slash"); time.sleep(0.5); check("? opens help", opened(p, "#help")); p.keyboard.press("Shift+Slash"); time.sleep(0.4); check("? closes help", not opened(p, "#help"))
    p.click("#toggle"); time.sleep(0.5); check("menu button opens the menu", opened(p)); p.click("#close"); time.sleep(0.4)

    def fly(seq):  # [(op, key, seconds after)]; metres covered in the last step
        for op, k, s in seq[:-1]: getattr(p.keyboard, op)(k); time.sleep(s)
        op, k, s = seq[-1]; a = cam(p); t = time.time()
        if op: getattr(p.keyboard, op)(k)
        time.sleep(s); d = dist(a, cam(p)) / (time.time() - t)
        for k in "wasd": p.keyboard.up(k)
        p.keyboard.up(" "); p.keyboard.up("Shift"); time.sleep(0.5); p.keyboard.press("0"); time.sleep(0.3); return d
    v = fly([("down", "w", 0.6), (None, "", 1.0)]); f = fly([("down", "w", 0.06), ("up", "w", 0.08), ("down", "w", 0.6), (None, "", 1.0)])
    check("W flies at the slider's speed", 2.5 < v < 3.5, f"{v:.2f} m/s"); check("double-tap W is three times as fast", 2.5 < f / max(v, 0.01) < 3.5, f"{f:.2f} m/s")
    for k in "asd":
        g = fly([("down", k, 0.06), ("up", k, 0.08), ("down", k, 0.6), (None, "", 0.8)]); check(f"double-tap {k.upper()}", g > 2.2 * v, f"{g:.2f} m/s")
    g = fly([("down", "w", 0.06), ("up", "w", 0.08), ("down", "w", 0.5), ("down", "d", 0.1), ("up", "w", 0.5), (None, "", 0.8)]); check("speed lasts while changing from W to D", g > 2.2 * v, f"{g:.2f} m/s")
    g = fly([("down", "w", 0.06), ("up", "w", 0.08), ("down", "w", 0.5), ("up", "w", 0.6), ("down", "w", 0.6), (None, "", 0.8)]); check("speed ends after a pause", g < 1.3 * v, f"{g:.2f} m/s")
    a = cam(p); p.keyboard.down(" "); time.sleep(0.6); up = cam(p)[1] - a[1]; p.keyboard.up(" "); p.keyboard.down("Shift"); time.sleep(0.6); dn = cam(p)[1] - a[1] - up; p.keyboard.up("Shift")
    check("Space goes up, Shift goes down", up > 0.8 and dn < -0.8, f"{up:.2f} {dn:.2f}")
    d0 = p.evaluate("window.viewerDebug().dir"); p.keyboard.down("ArrowLeft"); time.sleep(0.5); p.keyboard.up("ArrowLeft"); check("arrow key turns", dist(d0, p.evaluate("window.viewerDebug().dir")) > 0.3)
    a = cam(p); p.keyboard.down("Control"); p.keyboard.down("s"); time.sleep(0.4); p.keyboard.up("s"); p.keyboard.up("Control"); check("Ctrl combinations do not fly", dist(a, cam(p)) < 1e-6)
    p.mouse.click(500, 400); time.sleep(0.8); lock = p.evaluate("!!document.pointerLockElement"); print("     pointer lock in this browser:", lock)
    if lock: shot(p, "d5_locked"); check("locked: buttons are gone", p.evaluate("getComputedStyle(document.getElementById('dock')).opacity") == "0"); p.evaluate("document.exitPointerLock()"); time.sleep(0.5)
    time.sleep(4); n = p.evaluate("window.__raf"); time.sleep(2); n = p.evaluate("window.__raf") - n; check("ticks slow down while nothing changes", n < 10, f"{n / 2:.0f}/s")
    a = cam(p); p.keyboard.down("w"); time.sleep(0.5); p.keyboard.up("w"); check("and come back with a key", dist(a, cam(p)) > 0.8, f"{dist(a, cam(p)):.2f} m")
    finish(p, "desktop")
    p = page(b, block_storage=True); go(p, f"scene={PLAIN}"); check("without storage: help opens, page works", opened(p, "#help")); p.keyboard.press("Escape"); time.sleep(0.4); check("Esc closes help", not opened(p, "#help")); finish(p, "blocked storage")
    p = page(b); go(p, f"scene={PLAIN}"); check("second visit: no help", not opened(p, "#help")); p.emulate_media(reduced_motion="reduce"); p.click("#close"); time.sleep(0.1); check("reduced motion: closes at once", p.evaluate("getComputedStyle(document.getElementById('hud')).visibility") == "hidden"); finish(p, "second visit")


def phone(b):
    p = page(b, phone=True, seen=False); go(p, f"scene={PLAIN}"); T = Touch(p); W = 412
    check("phone, first visit: help opens", opened(p, "#help")); time.sleep(1); shot(p, "p1_help"); text_fits(p, "phone help")
    p.tap("#helpgo"); time.sleep(0.6); check("start button closes help", not opened(p, "#help")); check("menu is closed on a phone", not opened(p)); loaded(p); time.sleep(1); shot(p, "p2_view")
    for x, y in ((60, 860), (100, 500), (206, 880), (300, 600), (206, 300)): check(f"closed sheet leaves the view free at {x},{y}", under(p, x, y).startswith("CANVAS"), under(p, x, y))
    a = cam(p); T.drag((100, 700), (100, 640), 700, hold=lambda: (time.sleep(0.4), shot(p, "p5_stick"))); check("move stick works", dist(a, cam(p)) > 0.5, f"{dist(a, cam(p)):.2f} m")
    d0 = p.evaluate("window.viewerDebug().dir"); T.drag((330, 500), (250, 500), 300); check("dragging the right half turns", dist(d0, p.evaluate("window.viewerDebug().dir")) > 0.1)
    a = cam(p); T.drag((366, 805), (366, 806), 500); check("up button", cam(p)[1] > a[1] + 0.3)
    def open_(): p.tap("#toggle"); time.sleep(0.7); return opened(p)
    check("menu button opens the sheet", open_()); shot(p, "p3_sheet"); text_fits(p, "sheet")
    box = p.evaluate("(() => { const r = document.getElementById('hud').getBoundingClientRect(); return [r.top, r.height]; })()"); g = (W / 2 - 60, box[0] + 16); check("the view stays visible above the sheet", box[0] > 60, f"top {box[0]:.0f}")
    T.drag(g, (g[0], g[1] + 40), 500); time.sleep(0.6); check("a short slow pull springs back", opened(p))
    T.drag(g, (g[0], g[1] + 0.6 * box[1]), 500, hold=lambda: shot(p, "p4_drag")); time.sleep(0.5); check("swiping down closes", not opened(p)); check("view is free again", under(p, 206, 880).startswith("CANVAS"))
    check("opens again", open_()); T.drag(g, (g[0], g[1] + 90), 80); time.sleep(0.5); check("a quick flick closes", not opened(p))
    open_(); y = p.evaluate("(() => { const r = [...document.querySelectorAll('#hudbody .cap')].map((q) => q.getBoundingClientRect()).filter((q) => q.height > 0)[0]; return r.top + r.height / 2; })()")   # on a caption: a pull that starts on the speed slider moves the slider
    T.drag((W / 2, y), (W / 2, min(905, y + 0.45 * box[1])), 400); time.sleep(0.5); check("swiping down on the content closes", not opened(p))
    open_(); a = p.evaluate("window.viewerDebug().cam.concat(window.viewerDebug().dir)"); p.touchscreen.tap(200, 60); time.sleep(0.5); check("tapping outside closes", not opened(p)); check("without moving the camera", dist(a, p.evaluate("window.viewerDebug().cam.concat(window.viewerDebug().dir)")) < 1e-6)
    open_(); p.tap("#close"); time.sleep(0.5); check("x closes", not opened(p))
    open_(); v = p.evaluate("document.getElementById('speedv').textContent"); r = p.evaluate("(() => { const r = document.getElementById('speed').getBoundingClientRect(); return [r.left, r.top + r.height / 2, r.width]; })()")
    T.drag((r[0] + 0.2 * r[2], r[1]), (r[0] + 0.8 * r[2], r[1] + 10), 300); check("speed slider works and keeps the sheet open", opened(p) and p.evaluate("document.getElementById('speedv').textContent") != v); p.tap("#close"); time.sleep(0.4)
    finish(p, "phone")
    p = page(b, phone=True, land=True); go(p, f"scene={PLAIN}"); loaded(p); p.tap("#toggle"); time.sleep(0.8); shot(p, "p6_land"); check("landscape: sheet fits", p.evaluate("document.getElementById('hud').getBoundingClientRect().top") >= 40); finish(p, "landscape")


SPOTS = """async (id) => { const m = (await (await fetch('scenes.json')).json()).find((q) => q.id === id), out = [];
  for (const c of new Set([0, ...m.cells.boxes.map((b) => b[6])])) { const P = m.autoexp.pts.filter((q) => q[4] === c); if (!P.length) continue; const q = P[P.length >> 1];
    const w = m.waypoints.reduce((a, b) => (Math.hypot(b.pos[0] - q[0], b.pos[1] - q[1], b.pos[2] - q[2]) < Math.hypot(a.pos[0] - q[0], a.pos[1] - q[1], a.pos[2] - q[2]) ? b : a)); out.push([c, w.pos, w.dir]); } return out; }"""
JUMP = """([pos, dir]) => new Promise((done) => { const t0 = performance.now(), log = []; window.viewerDebug(pos, dir);
  const f = () => { const c = window.__v.cell(), S = window.__v.st(), all = (k) => S.filter((q) => (q[0] === c) === k).map((q) => q[2]); log.push([performance.now() - t0, c, Math.min(...all(true)), Math.max(...all(false))]);
    performance.now() - t0 < 4000 ? requestAnimationFrame(f) : done(log); }; requestAnimationFrame(f); })"""


def cells(b):
    if not CELLS: print("     no scene with view cells: skipped"); return
    p = page(b); go(p, f"scene={CELLS}&hud=0"); t0 = time.time(); mini = None
    while time.time() - t0 < 300:
        c = p.evaluate("document.getElementById('load').className"); mini = mini or (time.time() - t0 if c == "mini" else None)
        if c == "hidden": break
        if c == "mini" and not os.path.exists(f"{A.out}/c0_mini.png"): shot(p, "c0_mini")
        time.sleep(0.2)
    print(f"     first area complete after {mini and round(mini, 1)} s, everything after {time.time() - t0:.0f} s"); check("cells scene loads", c == "hidden", c); time.sleep(6)
    S = p.evaluate(SPOTS, CELLS)
    for rnd in (1, 2):
        for c, pos, d in S:
            L = p.evaluate(JUMP, [pos, d]); hole = [round(t) for t, k, new, old in L if t > 50 and new < 1 and old < 1]; t1 = next((t for t, k, new, old in L if k == c and new >= 1), None)
            check(f"round {rnd}, jump into area {c}", L[-1][1] == c and not hole and t1 is not None, f"new area complete after {t1 and round(t1)} ms, moments without a complete area: {len(hole)}")
            shot(p, f"c{rnd}_{c}"); print("     name shown:", p.evaluate("document.getElementById('cellname').textContent"), "| brightness", round(p.evaluate("window.__v.ae()"), 3))
    finish(p, "cells")


SAVINGS = "depth=1&wfree=0&free=0&warm=0&lodkeep=0&pbo=0&meter=sync&sleep=0&par=4"
def picture(b):
    import numpy as np
    from PIL import Image
    sid = CELLS or PLAIN; ref = {}
    for tag, q, ph in (("default", "", 0), ("again", "", 0), ("alloff", SAVINGS, 0), ("buf10", "buf=10", 0), ("buf8", "buf=8", 0), ("aext0", "aext=0", 0), ("phone", "", 1), ("phone_buf10", "buf=10", 1), ("phone_buf16", "buf=16", 1), ("phone_full", "sh=3&msd=0&" + SAVINGS, 1)):
        p = page(b, phone=bool(ph)); go(p, f"scene={sid}&hud=0&q=high&{q}"); loaded(p); p.add_style_tag(content="body > *:not(canvas) { display: none !important; }")
        S = p.evaluate(SPOTS, sid) if CELLS else [[0, None, None]]
        for c, pos, d in S:
            if pos: p.evaluate("([a, b]) => { window.viewerDebug(a, b); }", [pos, d])
            time.sleep(8); shot(p, f"a_{tag}_{c}"); im = np.asarray(Image.open(f"{A.out}/a_{tag}_{c}.png").convert("RGB")).astype(int)
            base = ref.setdefault((ph, c), im)
            if base is im: continue
            df = np.abs(im - base); Image.fromarray(np.clip(df * 8, 0, 255).astype("uint8")).save(f"{A.out}/a_{tag}_{c}_diff.png")
            print(f"     {tag:11s} area {c}: mean difference {df.mean():.3f}, 99.9 % below {np.percentile(df, 99.9):.0f}, max {df.max()} (of 255)", flush=True)
            if tag == "alloff": check(f"savings change nothing in area {c}", df.mean() < 0.5, f"mean {df.mean():.3f}")
        if p.errs: check(f"{tag}: no console errors", False, "\n       ".join(p.errs[:4]))
        p.context.close()


def rss(b):  # MB of all processes of the browser
    s = 0
    for q in b.new_browser_cdp_session().send("SystemInfo.getProcessInfo")["processInfo"]:
        try: s += int(open(f"/proc/{q['id']}/statm").read().split()[1]) * 4096
        except OSError: pass
    return s / 1e6


def bench(launch):
    for sid in dict.fromkeys(s for s in (CELLS, PLAIN) if s):
        for tag, q in (("default", ""), ("alloff", SAVINGS), ("buf10", "buf=10"), ("buf8", "buf=8"), ("aext0", "aext=0")):
            b = launch(); p = page(b); go(p, f"scene={sid}&bench={tag}&bstill=4&bt=20&{q}")
            try: p.wait_for_function("window.viewerBench", timeout=300000)
            except Exception: check(f"bench {sid} {tag}", False, "no result"); b.close(); continue
            R = p.evaluate("window.viewerBench"); m = next(x for x in R["phases"] if x["name"] == "move")
            print(f"     {sid} {tag:8s} moving: {m['renderFps']:.0f} frames/s, p95 {m['dtP95']} ms, max {m['dtMax']} ms, cpu {m['cpuMs']} ms, gpu {m['gpuMs']} ms | memory {rss(b):.0f} MB | {R['canvas']} {R['gpu']}", flush=True); b.close()


with sync_playwright() as pw:
    launch = lambda: pw.chromium.launch(headless=True, args=GPU)
    b = launch(); p = b.new_page(); p.goto(BASE + "scenes.json"); metas = json.loads(p.evaluate("document.body.textContent"))
    CELLS = A.scene or next((m["id"] for m in metas if m.get("cells") and m.get("autoexp")), None); PLAIN = A.plain or next((m["id"] for m in metas if not m.get("cells")), metas[0]["id"])
    p.goto("about:blank"); gl = p.evaluate("(() => { const c = document.createElement('canvas').getContext('webgl2'); const d = c && c.getExtension('WEBGL_debug_renderer_info'); return d ? c.getParameter(d.UNMASKED_RENDERER_WEBGL) : String(!!c); })()"); p.close()
    print("renderer:", gl, "| cells scene:", CELLS, "| plain scene:", PLAIN, flush=True)
    if "SwiftShader" in gl or gl in ("false", "true"): sys.exit("no GPU in this browser: nothing was checked")
    for name in A.only.split(","):
        print("==", name, flush=True)
        try: bench(launch) if name == "bench" else {"desktop": desktop, "phone": phone, "cells": cells, "picture": picture}[name](b)
        except Exception as e: check(name, False, "stopped: " + str(e)[:400])
    b.close()
print(SHOTS); print(f"{len(fails)} FAILED:" if fails else "all checks passed", *fails, sep="\n  "); sys.exit(bool(fails))
