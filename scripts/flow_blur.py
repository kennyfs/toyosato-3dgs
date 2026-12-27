#!/usr/bin/env python3
"""Total motion blur of a clip, measured from the video itself: blur = image motion per second x exposure time.
The image motion is the optical flow between consecutive raw fisheye frames (lens _00_), so it contains everything:
turning, shaking AND the walk past near surfaces (which the gyro cannot see: v / d, large beside a wall, zero far away).
Printed in pixels of the pipeline's pinhole views (f = 720 px): flow in fisheye px x 0.873 x fps x exposure.
Per clip: percentiles over textured pixels and sampled frames, the share of pixels above 1 / 2 / 4 px, the same by
angle from the lens axis, and the rotation-only blur of the same frames from the gyro (shake_blur.json, optional).
Usage: T=<site data dir> flow_blur.py OUT_JSON SEG [SEG ...] [--n 150] [--shake $T/check/shake_blur.json]
"""
import argparse, glob, json, os, numpy as np, av, cv2

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('segs', nargs='+'); ap.add_argument('--n', type=int, default=150)
ap.add_argument('--shake', default=''); ap.add_argument('--threads', type=int, default=2); a = ap.parse_args()
cv2.setNumThreads(a.threads); T = os.environ['T']; S = 720; K = 2880 / S * 0.873   # flow px at S -> pinhole px per frame
SH = json.load(open(a.shake)) if a.shake and os.path.exists(a.shake) else {}
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
yy, xx = np.mgrid[0:S, 0:S]; rr = np.hypot(xx - S / 2, yy - S / 2) / (S / 2); inside = rr < 0.90
zones = (('within 30 deg of the lens axis', rr < 0.33), ('30-60 deg', (rr >= 0.33) & (rr < 0.66)), ('60-85 deg', (rr >= 0.66) & (rr < 0.90)))
res = {}
print('clip  pairs  exposure | blur px p50 / p75 / p90 (textured pixels) | share > 1 / 2 / 4 px | p50 by angle: <30 / 30-60 / 60-85 deg | gyro only p50 / p90')
for seg in a.segs:
    import telemetry_parser
    f = glob.glob(f'{T}/raw/*_00_{seg}.insv')[0]; tp = telemetry_parser.Parser(f); ex = tp.telemetry()[0]['Exposure']['Data']
    et = np.array([e['t'] for e in ex]); ev = np.array([e['v'] for e in ex])
    c = av.open(f); st = c.streams.video[0]; st.thread_type = 'FRAME'; st.codec_context.thread_count = a.threads; fps = float(st.average_rate); n = st.frames
    want = np.linspace(int(3 * fps), n - int(3 * fps), a.n).astype(int); per = []; zb = [[] for _ in zones]; gy = []; allb = []
    for k in want:
        c.seek(int(max(0, k / fps - 1.0) / st.time_base), stream=st); prev = None; got = None
        for fr in c.decode(st):
            i = int(round(float(fr.pts * st.time_base) * fps))
            if i < k: continue
            y = cv2.resize(fr.to_ndarray(format='gray'), (S, S), interpolation=cv2.INTER_AREA)
            if prev is None: prev = (i, y); continue
            got = (prev[1], y, prev[0]); break
        if got is None: continue
        p, q, i0 = got; fl = dis.calc(p, q, None); mag = np.hypot(fl[..., 0], fl[..., 1])
        g = cv2.GaussianBlur(p.astype(np.float32), (0, 0), 1.5); tex = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) > 6
        t_exp = float(np.interp(i0 / fps, et, ev)) if len(et) else 1 / 120; b = mag * K * fps * t_exp; m = inside & tex
        if m.sum() < 2000: continue
        allb.append(b[m][::7]); per.append(float(np.median(b[m])))
        for z, (_, zm) in enumerate(zones):
            if (m & zm).sum() > 300: zb[z].append(float(np.median(b[m & zm])))
        if seg in SH and i0 < len(SH[seg]['blur']): gy.append(SH[seg]['blur'][i0])
    B = np.concatenate(allb); q = np.percentile(B, [50, 75, 90]); sh = [float((B > x).mean()) for x in (1, 2, 4)]
    zs = [float(np.median(z)) if z else float('nan') for z in zb]; t_med = float(np.median(np.interp(want / fps, et, ev))) if len(et) else 1 / 120
    print(f"{seg}   {len(per):4d}   1/{1 / t_med:.0f}   | {q[0]:.1f} / {q[1]:.1f} / {q[2]:.1f} | {100 * sh[0]:.0f}% / {100 * sh[1]:.0f}% / {100 * sh[2]:.0f}% | {zs[0]:.1f} / {zs[1]:.1f} / {zs[2]:.1f} | "
          + (f"{np.median(gy):.1f} / {np.percentile(gy, 90):.1f}" if gy else '-'), flush=True)
    res[seg] = {'pairs': len(per), 'exposure': t_med, 'p50_p75_p90': [float(x) for x in q], 'share_gt_1_2_4': sh, 'zone_p50': zs, 'frame_median': per,
                'gyro_p50': float(np.median(gy)) if gy else None}
json.dump(res, open(a.out, 'w'))
