"""Feature matching for run_sfm.py, optionally spread over several workstations.

match_pairs(db, pair_file, threads)          match + verify the listed pairs into db (one machine)
match_pairs_distributed(db, pair_file, ...)  split the list: one share here, one per remote host; each remote matches its
                                             share into a copy of the feature database and sends back only the new
                                             matches / two-view geometries, which are merged here (INSERT OR IGNORE).

Remote side: scripts/match_chunk.py. The feature database is copied to each host once (as feat.db next to the remote
work dir) and re-used while its image table is unchanged (signature = hash of image ids and names), so image ids agree
on all machines. The repository is on the shared home; each host has its own DATA dir with the same venv.
"""
import hashlib
import os
import shlex
import sqlite3
import subprocess
import time

import pycolmap


def match_options(threads):
    mo = pycolmap.FeatureMatchingOptions()
    mo.num_threads = threads
    mo.use_gpu = False
    mo.skip_image_pairs_in_same_frame = True
    return mo


def verify_options():
    vo = pycolmap.TwoViewGeometryOptions()
    vo.filter_stationary_matches = True
    return vo


def match_pairs(db_path, pair_file, threads):
    ip = pycolmap.ImportedPairingOptions()
    ip.match_list_path = pair_file
    pycolmap.match_image_pairs(db_path, matching_options=match_options(threads), pairing_options=ip,
                               verification_options=verify_options(), device=pycolmap.Device.cpu)


def image_signature(db_path):
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    h = hashlib.sha1()
    for i, n, c in db.execute("SELECT image_id, name, camera_id FROM images ORDER BY image_id"):
        h.update(f"{i} {n} {c}\n".encode())
    n_kp = db.execute("SELECT COUNT(*), COALESCE(SUM(rows), 0) FROM keypoints").fetchone()
    db.close()
    h.update(f"kp {n_kp}".encode())
    return h.hexdigest()


def existing_pairs(db_path):
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    s = {r[0] for r in db.execute("SELECT pair_id FROM two_view_geometries")}
    db.close()
    return s


def export_matches(work_db, out_db, skip=()):
    """Copy the matches and two-view geometries of work_db, except pair ids in skip (present before matching), into a
    fresh out_db (the remote's share)."""
    if os.path.exists(out_db):
        os.remove(out_db)
    db = sqlite3.connect(work_db)
    db.execute("ATTACH DATABASE ? AS o", (out_db,))
    db.execute("CREATE TEMP TABLE skip (pair_id INTEGER PRIMARY KEY)")
    db.executemany("INSERT INTO skip VALUES (?)", ((i,) for i in skip))
    for t in ("matches", "two_view_geometries"):
        sql = db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (t,)).fetchone()[0]
        assert sql.startswith(f"CREATE TABLE {t}") or sql.startswith(f"CREATE TABLE IF NOT EXISTS {t}"), sql
        db.execute(sql.replace(f"CREATE TABLE IF NOT EXISTS {t}", f"CREATE TABLE o.{t}", 1).replace(f"CREATE TABLE {t}", f"CREATE TABLE o.{t}", 1))
        db.execute(f"INSERT INTO o.{t} SELECT * FROM main.{t} WHERE pair_id NOT IN (SELECT pair_id FROM temp.skip)")
    db.commit()
    n = db.execute("SELECT COUNT(*) FROM o.two_view_geometries").fetchone()[0]
    db.close()
    return n


def merge_matches(db_path, part_db):
    db = sqlite3.connect(db_path, timeout=600)
    db.execute("ATTACH DATABASE ? AS p", (part_db,))
    before = db.execute("SELECT COUNT(*) FROM two_view_geometries").fetchone()[0]
    for t in ("matches", "two_view_geometries"):
        db.execute(f"INSERT OR IGNORE INTO main.{t} SELECT * FROM p.{t}")
    db.commit()
    after = db.execute("SELECT COUNT(*) FROM two_view_geometries").fetchone()[0]
    db.execute("DETACH DATABASE p")
    db.close()
    return after - before


def _ssh(host, cmd, **kw):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=60", host, cmd], **kw)


def match_pairs_distributed(db_path, pair_file, threads, hosts, remote_dir, remote_threads=16, log=print):
    """hosts: list of ssh names; remote_dir: work dir on each host (on its local data disk). Local share runs in-process."""
    pairs = [l for l in open(pair_file) if l.strip()]
    if not hosts or len(pairs) < 2000:
        match_pairs(db_path, pair_file, threads)
        return
    # Shares in proportion to matching threads (local first); dealt out round-robin by weight so every share covers all
    # segments and frame ranges (similar cost per pair).
    w = [threads] + [remote_threads] * len(hosts)
    shares, acc = [[] for _ in w], [0.0] * len(w)
    for p in pairs:
        k = min(range(len(w)), key=lambda j: acc[j])
        shares[k].append(p)
        acc[k] += 1.0 / w[k]
    base = os.path.splitext(pair_file)[0]
    files = []
    for k, sh in enumerate(shares):
        f = f"{base}.part{k}.txt"
        open(f, "w").writelines(sh)
        files.append(f)
    c = sqlite3.connect(db_path, timeout=600)  # fold any WAL into the main file before copying it elsewhere
    c.execute("PRAGMA wal_checkpoint(TRUNCATE)"); c.close()
    sig = image_signature(db_path)
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    procs = []
    t0 = time.time()
    for k, h in enumerate(hosts, start=1):
        rd = remote_dir
        r = _ssh(h, f"mkdir -p {rd} && cat {rd}/feat.db.sig 2>/dev/null", capture_output=True, text=True)
        if r.stdout.strip() != sig:
            tc = time.time()
            subprocess.run(["rsync", "-a", "--inplace", db_path, f"{h}:{rd}/feat.db"], check=True)
            log(f"[dist] copied feature database to {h} ({os.path.getsize(db_path) / 1e9:.1f} GB, {time.time() - tc:.0f} s)")
            _ssh(h, f"echo {sig} > {rd}/feat.db.sig", check=True)
        subprocess.run(["rsync", "-a", files[k], f"{h}:{rd}/pairs.txt"], check=True)
        cmd = (f"cd {shlex.quote(repo)} && . ./env.sh >/dev/null 2>&1; systemd-run --user --quiet --pipe --wait "
               f"-p CPUQuota=3200% -p TasksMax=2000 -E PATH=$PATH -E OMP_NUM_THREADS=2 -E MKL_NUM_THREADS=2 -E OPENBLAS_NUM_THREADS=2 -E NUMEXPR_NUM_THREADS=2 --working-directory=$PWD "
               f"python -u scripts/match_chunk.py {rd}/feat.db {rd}/pairs.txt {rd}/part.db --threads {remote_threads} "
               f"--sig {sig} > {rd}/match_chunk.log 2>&1; echo rc=$?")
        procs.append((h, subprocess.Popen(["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=60", h, cmd],
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
        log(f"[dist] {h}: {len(shares[k])} pairs started")
    log(f"[dist] local: {len(shares[0])} pairs")
    match_pairs(db_path, files[0], threads)
    log(f"[dist] local done {time.time() - t0:.0f} s")
    for h, p in procs:
        out = p.communicate()[0].strip()
        p.out = out
        log(f"[dist] {h}: {out.splitlines()[-1] if out else 'no output'} {time.time() - t0:.0f} s")
    for k, (h, p) in enumerate(procs, start=1):
        local_part = f"{base}.part{k}.db"
        ok = (p.returncode == 0 and (p.out or "").endswith("rc=0")
              and subprocess.run(["rsync", "-a", f"{h}:{remote_dir}/part.db", local_part]).returncode == 0)
        if ok:
            n = merge_matches(db_path, local_part)
            log(f"[dist] merged {h}: {n} pairs added")
            os.remove(local_part)
        else:
            tail = _ssh(h, f"tail -5 {remote_dir}/match_chunk.log", capture_output=True, text=True).stdout
            log(f"[dist] {h} FAILED, matching its share here instead: {tail}")
            match_pairs(db_path, files[k], threads)
        _ssh(h, f"rm -f {remote_dir}/part.db {remote_dir}/work.db")
    for f in files:
        os.remove(f)
    log(f"[dist] all shares merged {time.time() - t0:.0f} s")


def cleanup_remote(hosts, remote_dir):
    for h in hosts:
        _ssh(h, f"rm -rf {remote_dir}")
