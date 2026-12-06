"""Structural cost sweep for the globally sound C1 algorithm.

The only guaranteed reduction before global enumeration comes from robust
single-edge tests.  If ``R`` candidates have robust tests, the worst-case
joint search falls from ``2^|E|`` to ``2^(|E|-R)``.  Pairwise interference
components are deliberately not counted as a correctness-preserving saving
unless separability has been proved.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import Any, Dict, List

import numpy as np


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from diagnostic import find_diagnostic_tests, is_robust
from model_utils import random_causal_diagram


def one_trial(
    n_vertices: int,
    n_edges: int,
    n_bidir: int,
    candidate_count: int,
    latent_fraction: float,
    seed: int,
) -> Dict[str, Any]:
    graph = random_causal_diagram(
        n_V=n_vertices,
        n_edges=n_edges,
        n_U=n_bidir,
        seed=seed,
    )
    rng = np.random.default_rng(seed)
    # graph.edges is a set; sort so candidate selection is independent of
    # PYTHONHASHSEED and the sweep is reproducible from --seed alone.
    all_edges = sorted(graph.edges)
    if len(all_edges) < candidate_count:
        raise ValueError("Generated graph has fewer directed edges than requested candidates")
    selected_indices = rng.choice(
        len(all_edges),
        size=candidate_count,
        replace=False,
    )
    candidates = [tuple(all_edges[int(index)]) for index in selected_indices]

    latent_count = min(
        int(round(latent_fraction * n_vertices)),
        max(0, n_vertices - 2),
    )
    latent = set(
        rng.choice(
            np.asarray(sorted(graph.V), dtype=object),
            size=latent_count,
            replace=False,
        ).tolist()
    )
    observed = frozenset(graph.V - latent)

    robust = 0
    diagnosable = 0
    for edge in candidates:
        tests = find_diagnostic_tests(graph, observed, edge)
        if tests:
            diagnosable += 1
        if any(is_robust(graph, candidates, edge, test, observed) for test in tests):
            robust += 1

    unresolved = candidate_count - robust
    return {
        "candidate_count": candidate_count,
        "observed_count": len(observed),
        "diagnosable_count": diagnosable,
        "robust_count": robust,
        "unresolved_count": unresolved,
        "full_joint_candidates": 2 ** candidate_count,
        "post_robust_candidates": 2 ** unresolved,
        "saving_factor": 2 ** robust,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--K", type=int, default=100)
    parser.add_argument("--Es", nargs="+", type=int, default=[4, 6, 8, 10])
    parser.add_argument("--n-V", type=int, default=12)
    parser.add_argument("--n-edges", type=int, default=18)
    parser.add_argument("--n-bidir", type=int, default=3)
    parser.add_argument("--latent-frac", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=20260101)
    parser.add_argument("--out-dir", default=os.path.join(HERE, "outputs"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for candidate_count in args.Es:
        trials = [
            one_trial(
                args.n_V,
                args.n_edges,
                args.n_bidir,
                candidate_count,
                args.latent_frac,
                args.seed + 100003 * candidate_count + trial,
            )
            for trial in range(args.K)
        ]
        row = {
            "candidate_count": candidate_count,
            "trials": args.K,
            "mean_diagnosable": float(np.mean([x["diagnosable_count"] for x in trials])),
            "mean_robust": float(np.mean([x["robust_count"] for x in trials])),
            "mean_unresolved": float(np.mean([x["unresolved_count"] for x in trials])),
            "median_post_robust_candidates": float(
                np.median([x["post_robust_candidates"] for x in trials])
            ),
            "median_saving_factor": float(
                np.median([x["saving_factor"] for x in trials])
            ),
        }
        rows.append(row)
        print(
            f"|E|={candidate_count:>2} "
            f"robust={row['mean_robust']:.2f} "
            f"unresolved={row['mean_unresolved']:.2f} "
            f"median search={row['median_post_robust_candidates']:.0f} "
            f"saving={row['median_saving_factor']:.0f}x"
        )

    path = os.path.join(args.out_dir, "module2_alg1_cost.csv")
    with open(path, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV -> {path}")


if __name__ == "__main__":
    main()
