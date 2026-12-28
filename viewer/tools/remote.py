#!/usr/bin/env python3
"""Look at the viewer in a browser on another device (a phone): serves viewer folders with a small script in front of the page's own that sends the
page's errors here and runs what it is told, without a debugger.

  remote.py serve ROOT PORT      ROOT/NAME/index.html -> http://localhost:PORT/NAME/index.html (localhost through an SSH tunnel: WebGL workers need a secure address)
  remote.py run PORT 'JS' [SECONDS]      runs JS (async; its return value is printed as JSON) in the page that was opened last; window.__v holds the viewer's parts
  remote.py log PORT             the messages so far

window.__df = (draw) => { draw(); ... } in the page replaces the drawing of a picture (fuzz.js checks pictures that way). A tab that is no longer the last one opened
goes to /done.html, because its waiting requests would use up the browser's connections.

Listens on 127.0.0.1 only. ROOT/scenes and ROOT/lib are shared by all folders and may be kept by the browser."""
import gzip, http.server, itertools, json, os, re, sys, threading, time, urllib.parse, urllib.request

SCRIPT = """{ window.__log = []; const say = (s) => { window.__log.push(s); fetch("/post?k=log", { method: "POST", body: s }).catch(() => {}); };
for (const k of ["error", "warn"]) { const f = console[k].bind(console); console[k] = (...a) => { say(k + ": " + a.map((x) => x?.stack ?? String(x)).join(" ").slice(0, 900)); f(...a); }; }
addEventListener("error", (e) => say("error: " + (e.error?.stack ?? e.message))); addEventListener("unhandledrejection", (e) => say("error: rejected " + (e.reason?.stack ?? e.reason)));
addEventListener("webglcontextlost", () => say("error: context lost"), true); say("open " + location.href + " | " + navigator.userAgent);
const page = Math.random().toString(36).slice(2); (async () => { for (;;) { try { const r = await fetch("/next?page=" + page, { cache: "no-store" }); if (r.status !== 200) continue; const { id, js } = await r.json(); let v;
  try { v = await (0, eval)("(async () => {" + js + "\\n})()"); } catch (e) { v = "EXCEPTION " + (e?.stack ?? e); } await fetch("/post?k=" + id, { method: "POST", body: JSON.stringify(v ?? null) }); } catch { await new Promise((f) => setTimeout(f, 1000)); } } })(); }"""
HOOK = "let vis = null;\nwindow.__v = { get vis() { return vis; }, get parts() { return parts; }, get cur() { return cur; }, renderer, frames, camera, spark };\n"
log, todo, answers, cond, ids = [], [], {}, threading.Condition(), itertools.count(1); last = [None]


class H(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def parse_request(self):      # Chrome through adb once put the end of a TLS connection (17 03 03 ...) in front of a plain request
        r = self.raw_requestline
        if r[:1] < b" " and (m := re.search(rb"(GET|POST) /.*", r, re.S)): self.raw_requestline = m.group(0)
        return super().parse_request()
    def send(self, code, b=b"", kind="application/json", head=()):
        self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(b)))
        for k, v in head: self.send_header(k, v)
        self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        u = urllib.parse.urlparse(self.path); q = dict(urllib.parse.parse_qsl(u.query)); b = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if u.path == "/file": open(os.path.join("..", "file_" + re.sub(r"\W", "_", q["n"])), "wb").write(b); return self.send(204)      # a screenshot sent by the phone's shell
        b = b.decode(errors="replace")
        if u.path == "/run":
            with cond:
                i = str(next(ids)); todo.append({"id": i, "js": b}); cond.notify_all(); end = time.time() + float(q.get("s", 30))
                while i not in answers and time.time() < end: cond.wait(1)
                if i not in answers: todo[:] = [t for t in todo if t["id"] != i]
                r = answers.pop(i, json.dumps("NO ANSWER"))
            return self.send(200, r.encode())
        if q.get("k") == "log": log.append(time.strftime("%H:%M:%S ") + b)
        else:
            with cond: answers[q["k"]] = b; cond.notify_all()
        self.send(204)
    def do_GET(self):
        u = urllib.parse.urlparse(self.path); path = u.path
        if path == "/next":
            me = urllib.parse.parse_qs(u.query)["page"][0]
            with cond:
                if me not in seen: seen.add(me); last[0] = me
                end = time.time() + 20
                while time.time() < end and not todo and last[0] == me: cond.wait(1)
                t = todo.pop(0) if todo and last[0] == me else None
                if last[0] != me: t = {"id": "old", "js": "location.replace('/done.html')"}      # an older tab: stop asking, so that it does not use up the browser's connections
            return self.send(200, json.dumps(t).encode()) if t else self.send(204)
        if path == "/log": return self.send(200, "\n".join(log).encode(), "text/plain")
        f = self.translate_path(path)
        if path == "/done.html": return self.send(200, b"<!doctype html><title>done</title>This test tab can be closed.", "text/html")
        if not os.path.isfile(f): return self.send(404)
        b = open(f, "rb").read(); share = path.startswith(("/scenes/", "/lib/")); head = [("Cache-Control", "max-age=86400" if share else "no-store")]
        if path.endswith("/index.html"):
            s = b.decode(); assert s.count("let vis = null;\n") == 1 and s.count('<script type="importmap">') == 1
            b = s.replace('<script type="importmap">', f'<script>{SCRIPT}</script>\n<script type="importmap">').replace("let vis = null;\n", HOOK).replace("perf.render(drawFrame)", "perf.render(window.__df ? () => window.__df(drawFrame) : drawFrame)").replace('"./lib/', '"../lib/').encode()
        if path.endswith((".js", ".html", ".json")) and "gzip" in self.headers.get("Accept-Encoding", ""): b = gzip.compress(b, 6); head.append(("Content-Encoding", "gzip"))
        sent[0] += len(b); self.send(200, b, self.guess_type(f), head)


seen, sent = set(), [0]
if __name__ == "__main__":
    c, *a = sys.argv[1:] or ["help"]
    if c == "serve":
        os.chdir(a[0]); s = http.server.ThreadingHTTPServer(("127.0.0.1", int(a[1])), H); s.daemon_threads = True; s.serve_forever()
    elif c == "run": print(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{a[0]}/run?s={a[2] if len(a) > 2 else 30}", a[1].encode()), timeout=300).read().decode())
    elif c == "log": print(urllib.request.urlopen(f"http://127.0.0.1:{a[0]}/log", timeout=20).read().decode())
    else: sys.exit(__doc__)
