"""Run the 5-seed benchmark grid; each run is saved separately and skipped if already done.
Usage: python3 runner.py <clean.parquet> <outdir> [replication]"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stream

GRID = [("hybrid", "none", 0)] + [("hybrid", s, b) for s in ("random", "uncert") for b in (0.01, 0.05)] \
     + [("hybrid", "drift", 0.05), ("hybrid", "full", 1.0)] \
     + [(fs, s, b) for fs in ("static", "dynamic") for s, b in (("none", 0), ("uncert", 0.01))]

if len(sys.argv) > 3 and sys.argv[3] == "replication":
    GRID = [("hybrid", "none", 0), ("hybrid", "random", 0.05), ("hybrid", "uncert", 0.01), ("hybrid", "uncert", 0.05),
            ("hybrid", "full", 1.0), ("static", "none", 0), ("dynamic", "none", 0)]

d = pd.read_parquet(sys.argv[1]); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
for seed in range(5):
    for fs, s, b in GRID:
        f = f"{out}/{fs}_{s}_{b}_s{seed}.csv"
        if os.path.exists(f):
            continue
        r = stream.run(d, s, b, 0.75, seed, fs)
        r.to_csv(f, index=False)
        print(f, round(r.f1_at10.mean(), 4), flush=True)
