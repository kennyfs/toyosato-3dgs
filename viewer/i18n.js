// UI strings: Traditional Chinese (Taiwan), Japanese, English (US). Language: ?lang= > saved choice > browser > English.
const REPO = "https://github.com/kennyfs/toyosato-3dgs";

// Site strings (title, about, scene and cell names per language) come from site.json next to scenes.json
// (sites/<site>/viewer/site.json in the repo); applySite merges them in.
export function applySite(site) {
  for (const [l, S] of Object.entries(STR)) {
    if (site?.title?.[l]) S.title = site.title[l];
    S.about = (site?.about?.[l] ? site.about[l] + "<br>" : "") + S.credit;
    Object.assign(S.scenes, site?.scenes?.[l] ?? {});
    S.cells = site?.cells?.[l] ?? null;   // names of a scene's view cells, by index; null: the ones in scenes.json
  }
}

export const LANGS = { "zh-TW": "中文", ja: "日本語", en: "English" };

export const STR = {
  "zh-TW": {
    title: "3D Gaussian Splatting",
    menu: "選單", close: "關閉", help: "操作方式", start: "開始參觀",
    scene: "場景", lang: "語言",
    route: "拍攝路線", prev: "上一個拍攝點", next: "下一個拍攝點", reset: "起點",
    speed: "速度", exposure: "自動曝光", sync: "分頁視角同步", lockCell: "鎖定分區", everySplat: "畫出全部高斯", locked: (n) => `${n}・鎖定`,
    quality: "畫質", qualities: { perf: "省電", default: "標準", high: "高" },
    move: "移動方式", moves: { fly: "飛行", collide: "不穿牆", walk: "行走" },
    keyboard: "鍵盤", mouse: "滑鼠",
    keys: { move: "移動", fast: "連按兩下並按住可加速", up: "上升", down: "下降", look: "轉向", route: "前後拍攝點", reset: "回起點", exposure: "自動曝光", full: "全螢幕", menu: "選單", help: "操作方式" },
    mice: { click: "鎖定滑鼠", move: "轉向", wheel: "縮放", middle: "還原縮放", esc: "解除鎖定" },
    acts: { click: "點畫面", move: "移動", wheel: "滾輪", middle: "中鍵" },
    touch: { move: "拖曳移動", look: "拖曳轉向", updown: "上下", pinch: "兩指開合", zoom: "縮放", tap2: "兩指點兩下", unzoom: "還原縮放" },
    lockhint: "點一下畫面開始", fsHint: "點一下畫面進入全螢幕",
    loading: "載入中…", loadingScene: (n) => `正在載入${/^[\x20-\x7e]/.test(n) ? " " : ""}${n}`, loadingRest: "正在載入其他區域", preparing: "正在準備畫面",
    lost: "畫面中斷，請重新整理頁面", noGl: "這個瀏覽器的 WebGL 2 無法使用或受到限制，無法顯示場景",
    stat: (n, m) => `${n} splats・路線 ${m} m`, point: (i, n) => `${i} / ${n}`,
    credit: `作者 kennyfs・<a href="${REPO}" target="_blank" rel="noopener">GitHub 原始碼</a>`,
    scenes: {}, cells: null,
  },
  ja: {
    title: "3D Gaussian Splatting",
    menu: "メニュー", close: "閉じる", help: "操作方法", start: "見学を始める",
    scene: "シーン", lang: "言語",
    route: "撮影ルート", prev: "前の撮影地点", next: "次の撮影地点", reset: "スタート",
    speed: "速度", exposure: "自動露出", sync: "タブ間の視点同期", lockCell: "エリアを固定", everySplat: "全ガウシアンを描画", locked: (n) => `${n}・固定中`,
    quality: "画質", qualities: { perf: "省電力", default: "標準", high: "高" },
    move: "移動方法", moves: { fly: "飛行", collide: "壁で止まる", walk: "歩行" },
    keyboard: "キーボード", mouse: "マウス",
    keys: { move: "移動", fast: "2回押して長押しで加速", up: "上昇", down: "下降", look: "視点移動", route: "前後の撮影地点", reset: "スタートに戻る", exposure: "自動露出", full: "全画面", menu: "メニュー", help: "操作方法" },
    mice: { click: "マウスを固定", move: "視点移動", wheel: "ズーム", middle: "ズームを戻す", esc: "固定を解除" },
    acts: { click: "画面をクリック", move: "動かす", wheel: "ホイール", middle: "中ボタン" },
    touch: { move: "ドラッグで移動", look: "ドラッグで視点移動", updown: "上下", pinch: "ピンチ", zoom: "ズーム", tap2: "2本指でダブルタップ", unzoom: "ズームを戻す" },
    lockhint: "画面をクリックして開始", fsHint: "画面をタップして全画面表示",
    loading: "読み込み中…", loadingScene: (n) => `${n}を読み込み中`, loadingRest: "ほかのエリアを読み込み中", preparing: "表示を準備中",
    lost: "表示が中断されました。ページを再読み込みしてください", noGl: "このブラウザーではWebGL 2が使えないか制限されているため、シーンを表示できません",
    stat: (n, m) => `${n} splats・ルート ${m} m`, point: (i, n) => `${i} / ${n}`,
    credit: `制作 kennyfs・<a href="${REPO}" target="_blank" rel="noopener">GitHub（ソースコード）</a>`,
    scenes: {}, cells: null,
  },
  en: {
    title: "3D Gaussian Splatting",
    menu: "Menu", close: "Close", help: "Controls", start: "Start exploring",
    scene: "Scene", lang: "Language",
    route: "Capture route", prev: "Previous capture point", next: "Next capture point", reset: "Start",
    speed: "Speed", exposure: "Auto exposure", sync: "Sync tab views", lockCell: "Lock area", everySplat: "Draw every splat", locked: (n) => `${n} (locked)`,
    quality: "Quality", qualities: { perf: "Power saver", default: "Standard", high: "High" },
    move: "Movement", moves: { fly: "Fly", collide: "Solid walls", walk: "Walk" },
    keyboard: "Keyboard", mouse: "Mouse",
    keys: { move: "Move", fast: "Double-tap and hold to speed up", up: "Up", down: "Down", look: "Look", route: "Previous / next capture point", reset: "Back to start", exposure: "Auto exposure", full: "Fullscreen", menu: "Menu", help: "Controls" },
    mice: { click: "Lock mouse", move: "Look", wheel: "Zoom", middle: "Reset zoom", esc: "Unlock mouse" },
    acts: { click: "Click", move: "Move", wheel: "Wheel", middle: "Middle button" },
    touch: { move: "Drag to move", look: "Drag to look", updown: "Up / down", pinch: "Pinch", zoom: "Zoom", tap2: "Two-finger double-tap", unzoom: "Reset zoom" },
    lockhint: "Click to start", fsHint: "Tap for fullscreen",
    loading: "Loading…", loadingScene: (n) => `Loading ${n}`, loadingRest: "Loading other areas", preparing: "Preparing view",
    lost: "Display interrupted. Please reload the page.", noGl: "WebGL 2 is missing or restricted in this browser, so the scene cannot be shown.",
    stat: (n, m) => `${n} splats · ${m} m route`, point: (i, n) => `${i} / ${n}`,
    credit: `By kennyfs · <a href="${REPO}" target="_blank" rel="noopener">Source on GitHub</a>`,
    scenes: {}, cells: null,
  },
};

const norm = (l) => {
  l = (l || "").toLowerCase();
  if (l.startsWith("zh")) return "zh-TW";
  if (l.startsWith("ja")) return "ja";
  if (l.startsWith("en")) return "en";
  return null;
};

export function pickLang() {
  const q = norm(new URLSearchParams(location.search).get("lang"));
  if (q) return q;
  try { const s = norm(localStorage.getItem("lang")); if (s) return s; } catch { /* storage may be blocked */ }
  for (const l of navigator.languages ?? [navigator.language]) { const n = norm(l); if (n) return n; }
  return "en";
}

export function saveLang(l) { try { localStorage.setItem("lang", l); } catch { /* ignore */ } }
