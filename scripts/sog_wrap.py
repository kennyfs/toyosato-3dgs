#!/usr/bin/env python3
"""The viewer's own renderer (viewer/vis.js) reads a .sog's pictures as rows of 1024 splats. splat-transform writes them square, which shows up as missing and misplaced splats.
sog_wrap.py IN.sog OUT.sog ...: the same splats in the same order, pictures 1024 wide, lossless, ZIP without compression. Every picture is read back and compared."""
import io, json, sys, zipfile, numpy as np
from PIL import Image
W = 1024; PER = ("means_l", "means_u", "quats", "scales", "sh0", "shN_labels")
rd = lambda b: np.asarray(Image.open(io.BytesIO(b)).convert("RGBA"))
def wrap(src, dst):
    z = zipfile.ZipFile(src); n = json.loads(z.read("meta.json"))["count"]; h = -(-n // W); o = zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED)
    for i in z.namelist():
        b = z.read(i)
        if i.rsplit(".", 1)[0] in PER:
            a = rd(b).reshape(-1, 4)[:n]; q = np.zeros((h * W, 4), np.uint8); q[:n] = a; q[n:, 3] = 255 if i.startswith("quats") else 0; f = io.BytesIO()
            Image.fromarray(q.reshape(h, W, 4)).save(f, "WEBP", lossless=True, exact=True, quality=100, method=4); b = f.getvalue(); assert np.array_equal(rd(b).reshape(-1, 4)[:n], a), i
        o.writestr(i, b)
    o.close(); return n, h
if __name__ == "__main__":
    for s, d in zip(sys.argv[1::2], sys.argv[2::2]): print(d.split("/")[-1], *wrap(s, d), flush=True)
