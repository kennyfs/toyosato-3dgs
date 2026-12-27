"""DJI Osmo 360 (.OSV) support: per-unit lens calibration and per-frame rotation speed from the embedded djmd metadata.

Layout (verified on our own unit, 8K mode): video streams 0 (slave lens, faces the operator) and 1 (master lens, forward),
3840x3840 10-bit HEVC; djmd metadata stream (codec tag `djmd`), one protobuf sample per frame. Sample 0 carries
StreamMeta.6 = PanoDewarpParams with per-lens DewarpParams (slot 1 = native_refine_slave, 2 = native_refine_master):
fx, fy, cx, cy (1-4), k1-k4 (5-8), k5 (15), cam_extri_q (28, w x y z). Lens model: Kannala-Brandt with 5 terms,
    theta = angle from the optical axis (lens frame: x right, y down, z forward), phi = atan2(y, x)
    r = theta (1 + k1 th^2 + k2 th^4 + k3 th^6 + k4 th^8 + k5 th^10);  u = cx + fx r cos(phi),  v = cy + fy r sin(phi)
(OpenOSV GEOMETRY.md; reproduces DJI's r(90 deg) ~ 1773 px). Usable field 195.18 deg (97.59 deg off-axis).
Lens 0 here = stream 0 = slave = the operator side, matching the ONE X2 convention (L0 faces the photographer), so the
same view names (L1C forward ...) mean the same directions for both cameras.

Rolling shutter and attitude (measured 2026-12-27 on our unit, 8K 29.97 fps; class RollingShutter):
- Both lenses are read at the same time, top row first, LRO = 4766 ns per row (ClipMeta.13), 18.30 ms for the picture. Light
  flicker stripes on tripod clips give 18.28-18.32 ms for either lens and < 0.05 ms between them. ClipMeta.4 ("readout
  time", 24.02 ms) is not the readout.
- The middle of the exposure of row v is at frame stamp - exposure / 2 + LRO v (frame stamp = FrameMeta.1.2). Checked by
  fitting the time of solved poses at 1/240 and 1/1600: within 0.3 ms.
- FrameMeta.3.2.1 holds ~33 attitude samples a frame, 1.0065 ms apart; its field 1 is the time of the first one, on the clock
  of the frame stamp (lowest 32 bits). Field 4 ("offset") differs from clip to clip and is not needed.
- A quaternion (w, x, y, z) turns IMU axes into world axes. IMU_TO_RIG turns IMU axes into rig axes: the nominal axis swap
  plus a 1.0 degree mounting tilt of our unit, fitted to solved camera poses (residual 0.03-0.04 degrees per frame pair).
"""
import json
import struct
import subprocess

import numpy as np

BASELINE_M = 0.025  # lens centre separation (OpenOSV: "2.5 cm baseline"); only sets the tiny lens-1 view offset


def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if not c & 0x80:
            return r, i


def _fields(b):
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        fn, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 1:
            v = b[i:i + 8]; i += 8
        elif wt == 2:
            n, i = _varint(b, i)
            v = b[i:i + n]; i += n
        elif wt == 5:
            v = b[i:i + 4]; i += 4
        else:
            raise ValueError(f"wire type {wt}")
        yield fn, wt, v


def _get(b, *path):
    cur = [b]
    for p in path:
        cur = [v for m in cur for fn, wt, v in _fields(m) if fn == p]
    return cur


def _f32(v):
    return struct.unpack("<f", v)[0]


def djmd_packets(path):
    """[(pts_time, size, pos)] of the first djmd stream (the one carrying the calibration)."""
    pr = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", path],
                                   capture_output=True, text=True, check=True).stdout)
    idx = [s["index"] for s in pr["streams"] if s.get("codec_tag_string") == "djmd"][0]
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", str(idx), "-show_entries", "packet=pts_time,size,pos",
                          "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout.split()
    rows = [r.split(",") for r in out if r.count(",") == 2]
    return [(float(t), int(s), int(p)) for t, s, p in rows]


def read_calib(path, slots=(1, 2)):
    """Lens calibration of one .OSV as a JSON-able dict (lens 0 = slave/stream 0, lens 1 = master/stream 1)."""
    t, size, pos = djmd_packets(path)[0]
    with open(path, "rb") as f:
        f.seek(pos)
        b = f.read(size)
    pd = _get(b, 2, 6)
    assert pd, "no PanoDewarpParams in the first djmd sample"
    lenses = []
    for slot in slots:
        d = _get(pd[0], slot)[0]
        sc = {fn: _f32(v) for fn, wt, v in _fields(d) if wt == 5}
        q = {fn: _f32(v) for fn, wt, v in _fields(_get(d, 28)[0]) if wt == 5}
        lenses.append({"slot": slot, "fx": sc[1], "fy": sc[2], "cx": sc[3], "cy": sc[4],
                       "k": [sc[5], sc[6], sc[7], sc[8], sc.get(15, 0.0)], "width": sc[10], "height": sc[11],
                       "yaw_pitch_roll": [sc.get(12, 0.0), sc.get(13, 0.0), sc.get(14, 0.0)],
                       "cam_extri_q_wxyz": [q.get(1, 0.0), q.get(2, 0.0), q.get(3, 0.0), q.get(4, 0.0)]})
    return {"kind": "osmo360", "source": path.split("/")[-1], "lenses": lenses, "fov_limit_deg": 97.59,
            "baseline_m": BASELINE_M}


def quat_wxyz_to_R(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class KBLens:
    """Same interface as lens.MeiLens: R (v_rig = R v_cam), T (lens centre in the rig frame), project()."""

    def __init__(self, d, R, T, fov_limit_deg):
        self.fx, self.fy, self.cx, self.cy = d["fx"], d["fy"], d["cx"], d["cy"]
        self.k = np.array(d["k"], float)
        self.W, self.H = int(d["width"]), int(d["height"])
        self.R = np.asarray(R, float)
        self.T = np.asarray(T, float)
        self.fov_limit = np.deg2rad(fov_limit_deg)

    def project(self, rays):
        v = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
        th = np.arccos(np.clip(v[..., 2], -1, 1))
        ph = np.arctan2(v[..., 1], v[..., 0])
        t2 = th * th
        r = th * (1 + t2 * (self.k[0] + t2 * (self.k[1] + t2 * (self.k[2] + t2 * (self.k[3] + t2 * self.k[4])))))
        u = self.cx + self.fx * r * np.cos(ph)
        w = self.cy + self.fy * r * np.sin(ph)
        uv = np.stack([u, w], -1)
        valid = (th <= self.fov_limit) & (u >= 0) & (u <= self.W - 1) & (w >= 0) & (w <= self.H - 1)
        return uv, valid, th


def rig_from_calib(c, convention="lens_from_body"):
    """Two KBLens in the rig frame = lens-0 camera frame (lens 0 image is upright when the camera is upright).
    convention: how cam_extri_q is read. 'lens_from_body': d_lens = R(q) d_body (OpenOSV); 'body_from_lens': transposed."""
    Q = [quat_wxyz_to_R(l["cam_extri_q_wxyz"]) for l in c["lenses"]]
    if convention == "lens_from_body":
        R1 = Q[0] @ Q[1].T
    else:
        R1 = Q[0].T @ Q[1]
    T1 = np.array([0.0, 0.0, -c.get("baseline_m", BASELINE_M)])
    return [KBLens(c["lenses"][0], np.eye(3), np.zeros(3), c["fov_limit_deg"]),
            KBLens(c["lenses"][1], R1, T1, c["fov_limit_deg"])]


def rotation_speed(path, packets=None):
    """Per-frame rotation speed (deg/s) from the fused attitude quaternion batch of each frame (angle between the first
    and last entry; independent of the axis convention), and the per-frame accelerometer vector (camera units)."""
    packets = packets or djmd_packets(path)
    speed, acc = [], []
    with open(path, "rb") as f:
        for t, size, pos in packets:
            f.seek(pos)
            b = f.read(size)
            att = _get(b, 3, 3, 2, 1)
            Q = np.array([[_f32(_get(e, k)[0]) for k in (1, 2, 3, 4)] for e in _get(att[0], 3)]) if att else np.zeros((0, 4))
            if len(Q) >= 2:
                d = abs(float(Q[0] @ Q[-1])) / (np.linalg.norm(Q[0]) * np.linalg.norm(Q[-1]))
                speed.append(np.degrees(2 * np.arccos(min(1.0, d))) / ((len(Q) - 1) / 1000.0))
            else:
                speed.append(0.0)
            a = _get(b, 3, 2, 10)
            acc.append([_f32(v) for fn, wt, v in _fields(a[0]) if wt == 5][:3] if a else [0.0, 0.0, 0.0])
    return np.array(speed), np.array(acc)


IMU_TO_RIG = quat_wxyz_to_R([0.5052, -0.4950, 0.4957, 0.5040])


class RollingShutter:
    """Camera rotation during the readout of a frame, from the attitude samples in the file. Frames are counted as in
    render_views.py (round(pts * fps)); only the packets around the asked frame are read."""

    def __init__(self, path, imu_to_rig=IMU_TO_RIG):
        self.path, self.X = path, np.asarray(imu_to_rig, float)
        pk = djmd_packets(path)
        fps = (len(pk) - 1) / (pk[-1][0] - pk[0][0])
        self.packets = {int(round(t * fps)): (size, pos) for t, size, pos in pk}
        clip = _get(self._read(min(self.packets)), 1)[0]
        lro, self.height, direction = (int(_get(clip, *p)[0]) for p in ((13, 1), (14, 2), (5, 1)))
        if direction != 4:  # what our clips say; other modes may be read in another direction, which is not handled
            raise ValueError(f"{path}: sensor read direction {direction}, only 4 is verified")
        self.row_ms = lro / 1e6
        self.readout_ms = self.row_ms * self.height
        self._frames = {}

    def _read(self, n):
        size, pos = self.packets[n]
        with open(self.path, "rb") as f:
            f.seek(pos)
            return f.read(size)

    def _frame(self, n):
        """(stamp ms, exposure ms, time of the first attitude sample ms, quaternions wxyz)"""
        if n not in self._frames:
            fm = _get(self._read(n), 3)[0]
            stamp = _get(fm, 1, 2)[0]
            att = _get(fm, 3, 2, 1)[0]
            first = (_get(att, 1)[0] - stamp + (1 << 31)) % (1 << 32) - (1 << 31)  # stored as 32 bits
            Q = np.array([[_f32((_get(e, k) or [bytes(4)])[0]) for k in (1, 2, 3, 4)] for e in _get(att, 3)])
            num, i = _varint(_get(fm, 2, 4, 1)[0], 0)
            den, _ = _varint(_get(fm, 2, 4, 1)[0], i)
            if len(self._frames) > 8:
                self._frames.clear()
            self._frames[n] = (stamp / 1000.0, 1000.0 * num / den, (stamp + first) / 1000.0, Q)
        return self._frames[n]

    def attitude(self, n):
        """(times ms relative to the stamp of frame n, unit quaternions wxyz without sign jumps) around frame n"""
        near = [k for k in (n - 1, n, n + 1) if k in self.packets]
        stamp = self._frame(n)[0]
        starts = [self._frame(k)[2] for k in near]
        T, Q = [], []
        for i, k in enumerate(near):
            q = self._frame(k)[3]
            step = (starts[i + 1] - starts[i]) / len(q) if i + 1 < len(near) else (starts[i] - starts[i - 1]) / len(Q[-1])
            T.append(starts[i] - stamp + step * np.arange(len(q)))
            Q.append(q)
        T, Q = np.concatenate(T), np.concatenate(Q)
        Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
        flip = np.sign((Q[1:] * Q[:-1]).sum(1))
        Q[1:] *= np.cumprod(np.where(flip == 0, 1, flip))[:, None]
        return T, Q

    def rows(self, n, step=16):
        """(rows v, rotations R(v)): a direction d in the rig at the middle row's time is R(v) d in the rig when row v is
        exposed. Pictures corrected with it show the rig's attitude at the middle row."""
        T, Q = self.attitude(n)
        v = np.arange(0, self.height + step, step, dtype=float)
        t = -self._frame(n)[1] / 2 + self.row_ms * v
        t0 = -self._frame(n)[1] / 2 + self.row_ms * self.height / 2
        if t[0] < T[0] - 10 or t[-1] > T[-1] + 10:  # the first frame starts a few ms before its first sample (held)
            raise ValueError(f"{self.path}: no attitude samples for the whole readout of frame {n}")
        q = np.stack([np.interp(np.r_[t0, t], T, Q[:, k]) for k in range(4)], -1)
        A = np.array([self.X @ quat_wxyz_to_R(x).T for x in q])  # rig from world
        return v, A[1:] @ A[0].T

    def speed(self, n):
        """turning speed during the readout, deg/s"""
        v, R = self.rows(n)
        c = (np.trace(R[-1] @ R[0].T) - 1) / 2
        return float(np.degrees(np.arccos(np.clip(c, -1, 1))) / (self.row_ms * (v[-1] - v[0]) / 1000))
