#!/usr/bin/env python3
"""Match and verify a list of image pairs in an existing COLMAP database (same options as run_sfm.py's match step).
Usage: match_pairs.py DATABASE PAIRS.txt [--threads 12]   (PAIRS.txt: 'nameA nameB' per line; existing pairs are skipped)
"""
import argparse, sqlite3, time, pycolmap
ap = argparse.ArgumentParser(); ap.add_argument('db'); ap.add_argument('pairs'); ap.add_argument('--threads', type=int, default=12); a = ap.parse_args()
n = lambda: sqlite3.connect(a.db).execute('SELECT count(*) FROM two_view_geometries WHERE rows > 0').fetchone()[0]
before = n(); t = time.time()
mo = pycolmap.FeatureMatchingOptions(); mo.num_threads = a.threads; mo.use_gpu = False; mo.skip_image_pairs_in_same_frame = True
vo = pycolmap.TwoViewGeometryOptions(); vo.filter_stationary_matches = True
ip = pycolmap.ImportedPairingOptions(); ip.match_list_path = a.pairs
pycolmap.match_image_pairs(a.db, matching_options=mo, pairing_options=ip, verification_options=vo, device=pycolmap.Device.cpu)
print(f'matched {sum(1 for _ in open(a.pairs))} listed pairs in {time.time() - t:.0f} s; verified pairs {before} -> {n()}')
