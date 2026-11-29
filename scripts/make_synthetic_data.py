#!/usr/bin/env python3
"""Write a made-up CSV with the dataset's columns, for testing the pipeline without the real data.

  python scripts/make_synthetic_data.py synthetic.csv --rows 12330

The values are random. Results computed from this file mean nothing.
"""
import argparse, csv, os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
from ospi_canon import HEADER

MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITORS = ["Returning_Visitor", "New_Visitor", "Other"]


def rows(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        signal = rng.normal()
        counts = [int(rng.poisson(2)), int(rng.poisson(0.5)), int(rng.poisson(30 * np.exp(0.3 * signal)))]
        durations = [round(float(c * rng.exponential(40)), 3) for c in counts]
        bounce = round(float(rng.beta(1, 40)), 6)
        record = dict(zip(HEADER, [
            counts[0], durations[0], counts[1], durations[1], counts[2], durations[2], bounce,
            round(bounce + float(rng.beta(1, 30)), 6),
            round(float(rng.exponential(15)), 4) if signal + rng.normal() > 0.8 else 0,
            float(rng.choice([0, 0, 0, 0.4, 0.8])), str(rng.choice(MONTHS)),
            int(rng.integers(1, 5)), int(rng.integers(1, 8)), int(rng.integers(1, 10)), int(rng.integers(1, 10)),
            str(rng.choice(VISITORS, p=[0.84, 0.15, 0.01])), "TRUE" if rng.random() < 0.23 else "FALSE",
            "TRUE" if signal + rng.normal() > 1.6 else "FALSE"]))
        out.append([record[h] for h in HEADER])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--rows", type=int, default=12330)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    with open(a.path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows(a.rows, a.seed))
    print("wrote", a.path)
