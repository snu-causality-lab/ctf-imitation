"""Finite-sample sensitivity of CI diagnosis near unfaithfulness.

The known graph is ``X -> W`` and the true regime leaves the edge intact.
For binary variables,

    P(W=1 | X=x) = 1/2 + delta * (2x-1) / 2.

Every ``delta > 0`` is faithful, but small values are statistically close
to the unfaithful boundary ``delta=0``. The experiment reports how often
Algorithm 1 correctly returns the empty modified-edge set rather than
spuriously declaring ``X -> W`` removed.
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

from diagnostic import all_ci_statements, diagnose_or_abstain, oracle_from_samples
from model import CausalDiagram


def sample_regime(
    n: int,
    delta: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if not 0.0 <= delta <= 1.0:
        raise ValueError("delta must lie in [0,1]")
    x = rng.binomial(1, 0.5, size=n)
    p_w1 = 0.5 + 0.5 * delta * (2 * x - 1)
    w = rng.binomial(1, p_w1)
    return np.column_stack((x, w))


def one_setting(
    n: int,
    delta: float,
    trials: int,
    seed: int,
    familywise_alpha: float,
) -> Dict[str, Any]:
    graph = CausalDiagram(["X", "W"], directed_edges=[("X", "W")])
    observed = ("X", "W")
    candidate = ("X", "W")
    basis_size = len(all_ci_statements(observed))
    per_statement_alpha = familywise_alpha / basis_size

    correct = 0
    false_removal = 0
    unresolved = 0
    untestable = 0
    for trial in range(trials):
        rng = np.random.default_rng(seed + 100003 * trial)
        data = sample_regime(n, delta, rng)
        oracle = oracle_from_samples(
            data,
            observed,
            {"X": (0, 1), "W": (0, 1)},
            alpha=per_statement_alpha,
        )
        result = diagnose_or_abstain(
            graph,
            observed,
            [candidate],
            oracle,
            feasible_edge_set=lambda edge_set: edge_set in {
                frozenset(),
                frozenset({candidate}),
            },
        )
        untestable += int(result["status"] == "ci_untestable")
        if result["E_hat"] == frozenset():
            correct += 1
        elif result["E_hat"] == frozenset({candidate}):
            false_removal += 1
        else:
            unresolved += 1

    return {
        "n": n,
        "delta": delta,
        "trials": trials,
        "correct_no_action_rate": correct / trials,
        "false_removal_rate": false_removal / trials,
        "unresolved_rate": unresolved / trials,
        "ci_untestable_rate": untestable / trials,
        "familywise_alpha": familywise_alpha,
        "per_statement_alpha": per_statement_alpha,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", nargs="+", type=int, default=[500, 2000, 10000])
    parser.add_argument(
        "--deltas",
        nargs="+",
        type=float,
        default=[0.0, 0.02, 0.05, 0.10, 0.20],
    )
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260725)
    parser.add_argument("--familywise-alpha", type=float, default=0.05)
    parser.add_argument("--out-dir", default=os.path.join(HERE, "outputs"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for n in args.ns:
        for delta in args.deltas:
            row = one_setting(
                n,
                delta,
                args.trials,
                args.seed + 1000003 * n,
                args.familywise_alpha,
            )
            rows.append(row)
            print(
                f"n={n:<6} delta={delta:>5.2f} "
                f"correct={row['correct_no_action_rate']:.3f} "
                f"false-remove={row['false_removal_rate']:.3f}"
            )

    path = os.path.join(args.out_dir, "module2_near_faithfulness.csv")
    with open(path, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV -> {path}")


if __name__ == "__main__":
    main()
