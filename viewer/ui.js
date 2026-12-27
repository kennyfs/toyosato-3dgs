// The page's own controls: the menu (a floating panel on a desktop, a bottom sheet on a phone), the help dialog, and the
// small parts they are made of. Look and layout are in index.html's <style>.
export const $ = (id) => document.getElementById(id);

// Storage may be blocked (private windows, site settings): everything works without it.
export const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* not remembered */ } },
};

const PATHS = {
  menu: "M4 7h16M4 12h16M4 17h10", close: "M6 6l12 12M18 6 6 18", left: "M14.5 5.5 8 12l6.5 6.5", right: "M9.5 5.5 16 12l-6.5 6.5",
  help: "M8.8 9.2a3.3 3.3 0 1 1 4.9 3.1c-1.1.6-1.7 1.2-1.7 2.4M12 18.4v.1", pin: "M12 21s6.5-5.6 6.5-11a6.5 6.5 0 0 0-13 0c0 5.4 6.5 11 6.5 11ZM12 10v.1",
  down: "M6 9.5l6 6 6-6", up2: "M12 19V5M5.5 11.5 12 5l6.5 6.5", down2: "M12 5v14M5.5 12.5 12 19l6.5-6.5", turn: "M4 12h16M7.5 8 4 12l3.5 4M16.5 8l3.5 4-3.5 4",
};
export const icon = (name) => `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${PATHS[name]}"/></svg>`;

// Space flies up: a control that was clicked must not keep the focus. One reached with the keyboard keeps it.
let byKey = false;
export function setupFocus() {
  addEventListener("keydown", (e) => { if (e.key === "Tab" || e.target !== document.body) byKey = true; }, true);
  addEventListener("pointerdown", () => { byKey = false; }, true);
  const drop = (sel) => { const a = document.activeElement; if (!byKey && a?.matches?.(sel)) a.blur(); };
  document.addEventListener("click", () => drop("button, a, input[type=radio], input[type=checkbox], input[type=range]"));
  document.addEventListener("change", () => drop("select, input[type=radio], input[type=checkbox], input[type=range]"));
}

// A row of connected buttons of which one is chosen (radio buttons, so the arrow keys work).
export function segmented(el, name, values, value, onPick) {
  el.innerHTML = values.map((v) => `<label><input type="radio" name="${name}" value="${v}"><span></span></label>`).join("");
  const set = (v) => { for (const i of el.querySelectorAll("input")) i.checked = i.value === v; };
  el.addEventListener("change", (e) => onPick(e.target.value));
  set(value);
  return { set, label: (f) => { for (const i of el.querySelectorAll("input")) i.nextElementSibling.textContent = f(i.value); } };
}

export function fillSlider(input) { input.style.setProperty("--p", (input.value - input.min) / (input.max - input.min)); }

// ---- the menu ----
const CLOSE_SHARE = 0.3;      // a sheet dragged down by this share of its height closes,
const CLOSE_SPEED = 0.5;      // and so does one that is flicked down at this speed (px/ms)

export class Panel {
  constructor({ isSheet, onToggle }) {
    this.el = $("hud"); this.body = $("hudbody"); this.scrim = $("scrim"); this.isSheet = isSheet; this.onToggle = onToggle; this.open = false;
    this.el.inert = true;
    $("toggle").addEventListener("click", () => this.set(!this.open));
    $("close").addEventListener("click", () => this.set(false));
    this.scrim.addEventListener("pointerdown", (e) => { e.preventDefault(); this.set(false); });
    this.el.addEventListener("keydown", (e) => { if (e.key === "Escape") { e.stopPropagation(); this.set(false); } });
    this._bindDrag();
  }

  set(on) {
    if (on === this.open) return;
    this.open = on; this._drop();
    this.el.classList.toggle("open", on); this.el.inert = !on; $("dock").inert = on;   // its buttons are hidden behind the menu
    const sheet = this.isSheet();
    this.scrim.classList.toggle("open", on && sheet);
    $("toggle").setAttribute("aria-expanded", on);
    this.el.setAttribute("role", sheet ? "dialog" : "region");
    if (sheet) this.el.setAttribute("aria-modal", "true"); else this.el.removeAttribute("aria-modal");
    // Android's back gesture (and Esc) close the sheet instead of leaving the page, where the browser supports it.
    this.watcher?.destroy(); this.watcher = null;
    if (on && sheet && "CloseWatcher" in window) try { this.watcher = new CloseWatcher(); this.watcher.onclose = () => { this.watcher = null; this.set(false); }; } catch { /* needs a user gesture */ }
    if (byKey) (on ? $("close") : $("toggle")).focus();
    if (on) this.body.scrollTop = 0;
    this.onToggle?.(on, sheet);
  }

  // The layout changed between panel and sheet (window size): start over closed or open without the other's leftovers.
  relayout() { const on = this.open, f = this.onToggle; this.onToggle = null; this.set(false); if (on && !this.isSheet()) this.set(true); this.onToggle = f; }

  // Swiping the sheet down closes it: from its head at any time, from its content when that is scrolled to the top.
  _bindDrag() {
    const el = this.el, head = $("hudhead");
    let d = null;
    const start = (y) => { d = { y0: y, y, t: performance.now(), v: 0, h: el.offsetHeight }; el.classList.add("drag"); this.scrim.classList.add("drag"); };
    const move = (y) => {
      const t = performance.now(), dt = Math.max(1, t - d.t); d.v = 0.6 * ((y - d.y) / dt) + 0.4 * d.v; d.y = y; d.t = t;
      const dy = Math.max(0, y - d.y0);
      el.style.transform = `translateY(${dy}px)`; this.scrim.style.opacity = 1 - dy / d.h;
    };
    this._drop = () => { d = null; el.classList.remove("drag"); this.scrim.classList.remove("drag"); el.style.transform = this.scrim.style.opacity = ""; };   // lets go of the sheet
    const end = () => {
      if (!d) return;
      const close = d.y - d.y0 > CLOSE_SHARE * d.h || (d.v > CLOSE_SPEED && performance.now() - d.t < 100);
      if (close) this.set(false); else this._drop();
    };
    head.addEventListener("pointerdown", (e) => {
      if (!this.isSheet() || !this.open || d || e.target.closest("button")) return;
      try { head.setPointerCapture(e.pointerId); } catch { return; /* the pointer is gone already */ }
      start(e.clientY);
    });
    head.addEventListener("pointermove", (e) => { if (d && head.hasPointerCapture(e.pointerId)) move(e.clientY); });
    for (const t of ["pointerup", "pointercancel", "lostpointercapture"]) head.addEventListener(t, end);
    let from = null;   // a touch on the content that may become a drag
    this.body.addEventListener("touchstart", (e) => {
      from = this.isSheet() && e.touches.length === 1 && this.body.scrollTop <= 0 && !e.target.closest("input[type=range]") ? { x: e.touches[0].clientX, y: e.touches[0].clientY } : null;
    }, { passive: true });
    this.body.addEventListener("touchmove", (e) => {
      if (!from) return;
      const { clientX: x, clientY: y } = e.touches[0], dx = x - from.x, dy = y - from.y;
      if (!d) { if (Math.hypot(dx, dy) < 4) return; if (dy <= Math.abs(dx) || !e.cancelable) { from = null; return; } start(from.y); }
      if (e.cancelable) e.preventDefault();
      move(y);
    }, { passive: false });
    for (const t of ["touchend", "touchcancel"]) this.body.addEventListener(t, () => { from = null; end(); });
  }
}

// ---- help ----
const kbd = (s, cls = "") => `<kbd${cls && ` class="${cls}"`}>${s}</kbd>`;
const row = (keys, text) => `<dt>${keys}</dt><dd>${text}</dd>`;

function desktopHelp(L, exposure, cells) {
  const K = L.keys, M = L.mice, A = L.acts;
  return `<div class="fly">
    <div class="wasd">${kbd("W", "w")}${kbd("A")}${kbd("S")}${kbd("D")}</div><p><b>${K.move}</b>${K.fast}</p>
    <div class="lift">${kbd("Space")}<b>${K.up}</b>${kbd("Shift")}<b>${K.down}</b></div></div>
  <div class="two">
    <section><h3>${L.mouse}</h3><dl>${row(A.click, M.click)}${row(A.move, M.move)}${row(A.wheel, M.wheel)}${row(A.middle, M.middle)}${row(kbd("Esc"), M.esc)}</dl></section>
    <section><h3>${L.keyboard}</h3><dl>${row(kbd("←") + kbd("↑") + kbd("↓") + kbd("→"), K.look)}${row(kbd("[") + kbd("]"), K.route)}${row(kbd("0"), K.reset)}${exposure ? row(kbd("B"), K.exposure) : ""}${cells ? row(kbd("L"), L.lockCell) : ""}${row(kbd("F"), K.full)}${row(kbd("H"), K.menu)}${row(kbd("?"), K.help)}</dl></section>
  </div>`;
}

function touchHelp(L) {
  const T = L.touch;
  return `<div class="phone"><div><i class="stick"></i><b>${T.move}</b></div><div><i class="turn">${icon("turn")}</i><b>${T.look}</b></div>
    <span class="lifts"><b>${T.updown}</b><i>${icon("up2")}</i><i>${icon("down2")}</i></span></div>
  <dl>${row(T.pinch, T.zoom)}${row(T.tap2, T.unzoom)}</dl>`;
}

// Opens by itself on the first visit; after that with the "?" button or key.
export class Help {
  constructor({ touch }) {
    this.el = $("help"); this.touch = touch;
    this.el.addEventListener("click", (e) => { if (e.target === this.el || e.target.closest("[data-close]")) this.el.close(); });   // the element itself: its backdrop
    this.el.addEventListener("close", () => { store.set("help", "1"); this.first = false; if (!byKey) document.activeElement?.blur?.(); });   // the browser gives the focus back to the "?" button
  }
  get open() { return this.el.open; }
  render(L, exposure, cells) {
    this.args = [L, exposure, cells];
    $("helpttl").textContent = L.help; $("helpx").title = L.close; $("helpx").setAttribute("aria-label", L.close);
    $("helpbody").innerHTML = this.touch ? touchHelp(L) : desktopHelp(L, exposure, cells);
    $("helpgo").textContent = L.start; $("helpgo").hidden = !this.first;
  }
  show(first = false) { this.first = first; if (this.args) this.render(...this.args); if (!this.el.open) this.el.showModal();
    if (first && !byKey) $("helpgo").focus({ focusVisible: false });   // showModal focuses the x, with a ring around it
  }
  toggle() { if (this.el.open) this.el.close(); else this.show(); }
}
