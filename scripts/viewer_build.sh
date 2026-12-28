#!/usr/bin/env bash
# Assemble a viewer folder that can be served or published: the viewer from this repo, the site's texts, and a data folder's
# scenes. Usage: scripts/viewer_build.sh OUT DATA [SITE]
#   OUT   folder to write (made if missing; viewer files, lib/, scenes.json and scenes/ in it are replaced)
#   DATA  folder with scenes.json, scenes/ and lib/ (three.js and Spark), e.g. the last deployed build. It is only read.
#   SITE  whose sites/SITE/viewer/site.json to use (default: $SITE)
# Everything is a real copy except the big files under scenes/, which are hard links where the file system allows it.
# Safe to run again, e.g. after DATA's scenes were replaced. It ends with checks and fails when a file is missing.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
[ $# -ge 2 ] || { sed -n '2,8p' "$0"; exit 2; }
OUT=$1 DATA=$2 SITE=${3:-${SITE:-}}
SJ=$REPO/sites/$SITE/viewer/site.json
[ -n "$SITE" ] && [ -f "$SJ" ] || { echo "no site texts for SITE='$SITE'"; exit 1; }
for f in scenes.json scenes lib/three.module.js lib/three.core.js lib/spark.module.js; do [ -e "$DATA/$f" ] || { echo "missing in $DATA: $f"; exit 1; }; done
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd) DATA=$(cd "$DATA" && pwd)
[ "$OUT" != "$DATA" ] || { echo "OUT and DATA are the same folder"; exit 1; }
if [ -e "$OUT/lib" ] && [ ! -f "$OUT/.viewer_build" ]; then echo "$OUT was not made by this script: choose another folder"; exit 1; fi
rm -rf "$OUT/scenes" "$OUT/lib" "$OUT"/*.js "$OUT"/*.html "$OUT/scenes.json" "$OUT/site.json" "$OUT/.viewer_build"   # never write through an old hard link
cp "$REPO"/viewer/index.html "$REPO"/viewer/*.js "$OUT/"
cp -r "$DATA/lib" "$OUT/lib"; cp "$DATA/scenes.json" "$OUT/scenes.json"; cp "$SJ" "$OUT/site.json"; : > "$OUT/.viewer_build"
cp -al "$DATA/scenes" "$OUT/scenes" 2>/dev/null || { rm -rf "$OUT/scenes"; cp -r "$DATA/scenes" "$OUT/scenes"; echo "scenes copied (no hard links here)"; }
python3 - "$OUT" <<'P'
import json, os, re, sys
out = sys.argv[1]; bad = []; P = lambda f: os.path.join(out, f)
metas = json.load(open(P("scenes.json"))); need = set()
for m in metas:
    need |= {q["url"] for q in m.get("parts") or []} | set(m.get("urls") or []) | {m[k] for k in ("url", "collision") if isinstance(m.get(k), str)} | {(m.get("sky") or {}).get("url")} | set(((m.get("vis") or {}).get("lists") or {}).values())
need = {re.sub(r"\?.*", "", u) for u in need if u and "://" not in u}
bad += [f"missing or empty: {u}" for u in sorted(need) if not (os.path.exists(P(u)) and os.path.getsize(P(u)))]
import io, zipfile
def width(f):      # vis.js reads the pictures of a .sog as rows of 1024 splats (scripts/sog_wrap.py makes them so)
    b = zipfile.ZipFile(f).read("means_l.webp"); k = b[12:16]; return 1 + (int.from_bytes(b[21:25], "little") & 0x3fff) if k == b"VP8L" else 1 + int.from_bytes(b[24:27], "little") if k == b"VP8X" else 0
bad += sorted({f"{q['url']}: pictures {width(P(q['url']))} wide, vis.js needs 1024 (scripts/sog_wrap.py)" for m in metas if m.get("vis") for q in m["parts"] if os.path.exists(P(q["url"])) and width(P(q["url"])) != 1024})
stamps = set()
for f in [f for f in os.listdir(out) if f.endswith((".js", ".html"))]:
    s = open(P(f)).read(); stamps |= set(re.findall(r'\?v=(\d+)"', s)) | set(re.findall(r'const BUILD = "(\d+)"', s))
    bad += [f"{f} imports {g}, which is not there" for g in re.findall(r'(?:from|import) "\./([\w.]+)', s) if not os.path.exists(P(g))]
if len(stamps) != 1: bad.append(f"different version stamps: {sorted(stamps)}")
for d, _, fs in os.walk(out):
    if not d.startswith(P("scenes")): bad += [f"{f} is a hard link" for f in fs if os.stat(os.path.join(d, f)).st_nlink > 1]
print(f"{out}: {len(metas)} scenes, {len(need)} data files, {sum(os.path.getsize(P(u)) for u in need if os.path.exists(P(u))) / 1e6:.0f} MB, version {'/'.join(sorted(stamps))}")
print("\n".join(bad) or "checks passed"); sys.exit(bool(bad))
P
