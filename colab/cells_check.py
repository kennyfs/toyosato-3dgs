# Browser check of the view-cell viewer on the Colab VM: serve SITE_DIR, load one scene, jump to the poses of POSES.json ([{name, at: [u,v,z,heading,pitch], cell}]),
# screenshot each, compare the active cell with the expected one; "force": N shows cell N anywhere; "walk": true entries move there from the previous pose in 0.2 m steps and report every cell change. "fov": F sets the vertical field of view, "ae": false/true switches auto exposure, and "clean": true hides the UI from that pose on (put such poses last); poses without "cell" are not checked.
# Usage: python cells_check.py SITE_DIR POSES.json OUT_DIR SCENE_ID. The served copy gets a test hook (window.__v); the site itself is not changed.
import http.server, functools, json, os, sys, threading, time
from playwright.sync_api import sync_playwright
site, pf, out, sid = sys.argv[1:5]; os.makedirs(out, exist_ok=True); P = json.load(open(pf))
p_ = site + "/index.html"; s = open(p_).read(); k = "const clock = new THREE.Clock();\n"; assert s.count(k) == 1
open(p_, "w").write(s.replace(k, "window.__v = { setPose, getPose, cell: () => cellNow, st: () => parts.map((q) => [q.cell, q.state, q.fade, q.n]), ae: () => aeS, curve: () => (curveC ? curveG : 0), aeOn: (v) => { aeOn = v; }, fov: (f) => { camera.fov = f; camera.updateProjectionMatrix(); frames.invalidate(); }, force: (c) => { const k = cur.cells; k.orig ??= k.boxes; k.boxes = c == null ? k.orig : c === 0 ? [] : [[-999, 999, -999, 999, -99, 99, c]]; } };\n" + k))
class H(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8766), functools.partial(H, directory=site)); threading.Thread(target=srv.serve_forever, daemon=True).start()
os.makedirs("/tmp/egl", exist_ok=True); lib = next((d for d in ("/usr/lib64-nvidia", "/usr/lib/x86_64-linux-gnu") if os.path.exists(d + "/libEGL_nvidia.so.0")), None); print("nvidia EGL:", lib)
if lib: json.dump({"file_format_version": "1.0.0", "ICD": {"library_path": lib + "/libEGL_nvidia.so.0"}}, open("/tmp/egl/10_nvidia.json", "w")); os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/tmp/egl/10_nvidia.json"
gpu = ["--ignore-gpu-blocklist", "--enable-gpu", "--use-gl=angle", "--use-angle=gl-egl"]; cpu = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
with sync_playwright() as pw:
    for name, args in (("gpu", gpu), ("cpu", cpu)):
        b = pw.chromium.launch(headless=True, args=["--no-sandbox"] + args); p = b.new_page(viewport={"width": 1280, "height": 720} if name == "gpu" else {"width": 800, "height": 450}); errs = []
        p.on("console", lambda m: errs.append(f"[{m.type}] {m.text[:200]}") if m.type in ("error", "warning") else None); p.on("pageerror", lambda e: errs.append(f"[pageerror] {str(e)[:200]}"))
        p.goto(f"http://127.0.0.1:8766/index.html?scene={sid}&hud=0&at=" + ",".join(map(str, P[0]["at"])), wait_until="load")
        def shot(path):
            try: p.screenshot(path=path, type="jpeg", quality=88, timeout=90000)
            except Exception as e: print("  SCREENSHOT FAILED", os.path.basename(path), str(e).split("\n")[0], flush=True)
        r = p.evaluate("(() => { const c = document.createElement('canvas').getContext('webgl2'); const d = c && c.getExtension('WEBGL_debug_renderer_info'); return d ? c.getParameter(d.UNMASKED_RENDERER_WEBGL) : String(!!c); })()"); print(name, "renderer:", r, flush=True)
        if name == "gpu" and ("SwiftShader" in r or r in ("false", "", "true")): b.close(); continue
        t0 = time.time()
        while time.time() - t0 < 400 and not p.evaluate("document.getElementById('load')?.classList.contains('hidden')"): time.sleep(1)
        print("loaded in %.0f s" % (time.time() - t0), "parts [cell, state, fade, n]:", p.evaluate("window.__v.st()"), flush=True); bad = 0; last = P[0]["at"]
        for i, q in enumerate(P):
            p.evaluate("c => { try { window.__v.force(c); } catch { if (c != null) throw new Error('scene has no cells'); } }", q.get("force"))   # scenes without cells have nothing to force
            if q.get("fov"): p.evaluate("f => window.__v.fov(f)", q["fov"])       # e.g. a fixed vertical field of view for comparisons
            if "ae" in q: p.evaluate("v => window.__v.aeOn(v)", q["ae"])          # auto exposure off (false) or on from this pose on
            if q.get("clean"): p.add_style_tag(content="body > *:not(canvas) { display: none !important; }")   # picture only, no UI
            if q.get("walk"):
                a, c = last, q["at"]; n = max(2, int(max(abs(a[j] - c[j]) for j in range(3)) / 0.2)); prev = p.evaluate("window.__v.cell()"); ch = 0
                for j in range(1, n + 1):
                    p.evaluate("q => window.__v.setPose(q)", [a[m] + (c[m] - a[m]) * j / n for m in range(5)]); time.sleep(0.15); now = p.evaluate("window.__v.cell()")
                    if now != prev:
                        ch += 1; print(f"  walk to {q['name']}: cell {prev} -> {now} at {[round(a[m] + (c[m] - a[m]) * j / n, 2) for m in range(3)]}", flush=True); prev = now
                        shot(f"{out}/{i:02d}_{q['name']}_change{ch}.jpg")
            else: p.evaluate("q => window.__v.setPose(q)", q["at"])
            time.sleep(4 if name == "gpu" else 8); cell = p.evaluate("window.__v.cell()"); ok = cell == q.get("cell", cell); bad += not ok
            shot(f"{out}/{i:02d}_{q['name']}.jpg"); print(f"{q['name']:18s} cell {cell} expected {q.get('cell', '-')} {'ok' if ok else 'WRONG'} brightness {p.evaluate('window.__v.ae()'):.2f} curve {p.evaluate('window.__v.curve()')} shown {[x[0] for x in p.evaluate('window.__v.st()') if x[2] > 0]}", flush=True); last = q["at"]
        fps = p.evaluate("() => new Promise((r) => { let n = 0; const t = performance.now(); const f = () => { n++; performance.now() - t < 4000 ? requestAnimationFrame(f) : r(n / 4); }; f(); })"); print("frames per second %.0f" % fps, "wrong cells", bad)
        print("\n".join(errs[:20]) or "no console errors"); b.close(); break
