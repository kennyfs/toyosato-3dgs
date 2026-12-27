#!/usr/bin/env python3
"""Remote share of a distributed matching run (see toyo/sfm_match.py).
Usage: match_chunk.py FEAT_DB PAIRS OUT_DB [--threads 16] [--sig SHA1]
Copies FEAT_DB to work.db next to it, matches + verifies the listed pairs there, and writes only the newly added
matches / two-view geometries to OUT_DB. Prints MATCH_CHUNK_DONE."""
import argparse
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from toyo.sfm_match import existing_pairs, export_matches, image_signature, match_pairs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("feat_db")
ap.add_argument("pairs")
ap.add_argument("out_db")
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--sig", default="")
a = ap.parse_args()
t = time.time()
if a.sig and image_signature(a.feat_db) != a.sig:
    sys.exit("feature database signature differs from the caller's")
work = os.path.join(os.path.dirname(a.feat_db), "work.db")
shutil.copyfile(a.feat_db, work)
pre = existing_pairs(work)
n_pairs = sum(1 for l in open(a.pairs) if l.strip())
print(f"{n_pairs} pairs, {len(pre)} already in the database; copy {time.time() - t:.0f} s", flush=True)
match_pairs(work, a.pairs, a.threads)
print(f"matched {time.time() - t:.0f} s", flush=True)
n = export_matches(work, a.out_db, pre)
os.remove(work)
print(f"exported {n} pairs {time.time() - t:.0f} s", flush=True)
print("MATCH_CHUNK_DONE", flush=True)
