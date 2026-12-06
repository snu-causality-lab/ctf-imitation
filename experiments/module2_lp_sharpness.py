"""Regression check for the graph-sharp eight-state bow program.

For random positive ``P(X,W)`` tables, compare the LP extrema over
``(X,W_0,W_1)`` with the closed-form attainable bounds.  This validates the
implemented program directly; it does not compare two outer relaxations.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import Dict, Tuple

import numpy as np


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from partial_id_nde import bow_bounds_8state, bow_bounds_closed_form


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--K", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260101)
    parser.add_argument("--out-dir", default=os.path.join(HERE, "outputs"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    rows = []
    max_error = 0.0
    for trial in range(args.K):
        probabilities = rng.dirichlet(np.ones(4))
        p_xw: Dict[Tuple[int, int], float] = {
            (0, 0): float(probabilities[0]),
            (0, 1): float(probabilities[1]),
            (1, 0): float(probabilities[2]),
            (1, 1): float(probabilities[3]),
        }
        for a in (0, 1):
            lp_lower, lp_upper = bow_bounds_8state(p_xw, a)
            exact_lower, exact_upper = bow_bounds_closed_form(p_xw, a)
            error = max(
                abs(lp_lower - exact_lower),
                abs(lp_upper - exact_upper),
            )
            max_error = max(max_error, error)
            rows.append({
                "trial": trial,
                "a": a,
                "lp_lower": lp_lower,
                "lp_upper": lp_upper,
                "closed_lower": exact_lower,
                "closed_upper": exact_upper,
                "max_abs_error": error,
            })

    path = os.path.join(args.out_dir, "module2_lp_sharpness.csv")
    with open(path, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"K={args.K}, comparisons={len(rows)}, max_abs_error={max_error:.3e}")
    print(f"CSV -> {path}")
    if max_error > 1e-9:
        raise SystemExit("LP and attainable closed-form bounds disagree")


if __name__ == "__main__":
    main()
