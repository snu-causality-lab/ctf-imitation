"""Interference example for Algorithm 1 (paper Section 4 / Fig 2).

Tests the global complete-signature step of `diagnose()` on the smallest
interference instance described in the paper:

  Graph (latent L):
      Z -> X,   Z -> W,   X -> L,   L -> W
  Observed O = {Z, X, W};  candidates E = { e1=(X,L), e2=(L,W) }.

Both candidates share the same indirect test  X _||_ W | Z, since
severing either e1 or e2 destroys the X->L->W chain (L is latent and
the latent projection contains an induced X->W). Pairwise interference
puts e1 and e2 in a single non-robust component {e1, e2}.

The script compares
  (Alg 1)  full diagnose() with global joint-set enumeration and
           abstention when the compatible family is non-singleton.
  (Naive)  per-edge thresholding: for each candidate ei, evaluate its
           individual test on regime data; if CI holds, declare
           ei in \hat E*. (No interference handling.)

Across the four ground-truth scenarios E* in
   { emptyset, {e1}, {e2}, {e1,e2} }
we report
  - Soundness   Pr[ \hat E* subseteq E* ]
  - Exact match Pr[ \hat E* = E* ]
  - Abstention  Pr[ U_undiag != emptyset ]   (Alg 1 only)
for each (method, n).

Usage
-----
  python experiments/module2_interference.py
  python experiments/module2_interference.py --K 200 --ns 200 1000 5000 25000
"""
from __future__ import annotations
import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402

from model import CausalDiagram  # noqa: E402
from model_utils import random_scm  # noqa: E402
from ctf_intervention import sample_ctf, query_ctf  # noqa: E402
from diagnostic import (  # noqa: E402
    diagnose, find_diagnostic_test, oracle_from_samples, UntestableCIError,
)


Edge = Tuple[str, str]


# -----------------------------------------------------------------------------
# Graph (Fig 2)
# -----------------------------------------------------------------------------

def _interference_graph() -> CausalDiagram:
    """Z -> X, Z -> W, X -> L, L -> W. L latent; O = {Z, X, W}."""
    return CausalDiagram(
        ["Z", "X", "L", "W"],
        directed_edges=[("Z", "X"), ("Z", "W"), ("X", "L"), ("L", "W")],
    )


CANDIDATES: List[Edge] = [("X", "L"), ("L", "W")]
A_PRIME: Dict[Edge, int] = {("X", "L"): 1, ("L", "W"): 1}
O_VARS: List[str] = ["Z", "X", "W"]


SCENARIOS: List[Tuple[str, List[Edge]]] = [
    ("E_empty",       []),
    ("E_e1",          [("X", "L")]),
    ("E_e2",          [("L", "W")]),
    ("E_e1_and_e2",   [("X", "L"), ("L", "W")]),
]


# -----------------------------------------------------------------------------
# Random SCM with non-degenerate effect on W
# -----------------------------------------------------------------------------

EFFECT_THRESHOLD = 0.10
MAX_REJECTION_TRIES = 500


def _expert_effect_on_W(scm, true_E_star: List[Edge]) -> float:
    """|P(W_{X*^E}=1) - P(W=1)| via analytic enumeration. Used as a
    non-degeneracy filter for the random SCM. For E*=emptyset this is
    trivially 0; we then accept any random SCM (no rejection)."""
    if not true_E_star:
        return float("inf")
    ctf = {e: A_PRIME[e] for e in true_E_star}
    p_regime = query_ctf(scm=scm, outcome="W", condition={},
                         intervention={}, ctf_intervention=ctf)
    p_natural = query_ctf(scm=scm, outcome="W", condition={},
                          intervention={}, ctf_intervention=None)
    return abs(p_regime[(1,)] - p_natural[(1,)])


def _build_scm(true_E_star: List[Edge], np_seed: int):
    np.random.seed(np_seed)
    G = _interference_graph()
    best, best_eff = None, -1.0
    for _ in range(MAX_REJECTION_TRIES):
        scm = random_scm(G)
        eff = _expert_effect_on_W(scm, true_E_star)
        if eff > best_eff:
            best, best_eff = scm, eff
        if eff >= EFFECT_THRESHOLD:
            return scm
    return best


# -----------------------------------------------------------------------------
# Sampling and oracle
# -----------------------------------------------------------------------------

def _sample_regime(scm, true_E_star: List[Edge], n: int,
                   rng: np.random.Generator) -> np.ndarray:
    G = _interference_graph()
    var_order = list(G.causal_order())
    ctf = {e: A_PRIME[e] for e in true_E_star} if true_E_star else None
    arr = sample_ctf(scm=scm, size=n, ctf_intervention=ctf or {},
                     user_order=var_order, rng=rng)
    cols = [var_order.index(v) for v in O_VARS]
    return arr[:, cols]


# -----------------------------------------------------------------------------
# Methods
# -----------------------------------------------------------------------------

def _alg1(G: CausalDiagram, oracle):
    out = diagnose(G, O_VARS, CANDIDATES, oracle)
    return out["E_hat"], out["U_undiag"]


def _naive(G: CausalDiagram, oracle) -> FrozenSet[Edge]:
    """Naive baseline: build a per-edge diagnostic test and threshold
    independently, with no interference-graph correction. False positive
    by construction whenever two edges share a single test."""
    O = frozenset(O_VARS)
    hat: List[Edge] = []
    for e in CANDIDATES:
        tau = find_diagnostic_test(G, O, e)
        if tau is None:
            continue
        C, D, S = tau
        if oracle(C, D, S):
            hat.append(e)
    return frozenset(hat)


# -----------------------------------------------------------------------------
# Per-trial driver
# -----------------------------------------------------------------------------

def _run_trial(scenario: str, true_E_star: List[Edge], n: int,
               seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    scm = _build_scm(true_E_star, np_seed=seed)
    G = _interference_graph()
    truth = frozenset(tuple(e) for e in true_E_star)

    data = _sample_regime(scm, true_E_star, n, rng)
    domains = {v: (0, 1) for v in O_VARS}
    oracle = oracle_from_samples(data, O_VARS, domains, alpha=0.05)

    alg_untestable = naive_untestable = False
    try:
        E_hat_alg, U_alg = _alg1(G, oracle)
    except UntestableCIError:
        E_hat_alg, U_alg, alg_untestable = None, None, True
    try:
        E_hat_naive = _naive(G, oracle)
    except UntestableCIError:
        E_hat_naive, naive_untestable = None, True
    committed = E_hat_alg if E_hat_alg is not None else frozenset()

    return {
        "scenario": scenario,
        "n": n,
        # Algorithm 1
        "alg1_E_hat": sorted(E_hat_alg) if E_hat_alg is not None else None,
        "alg1_U": sorted(U_alg) if U_alg is not None else None,
        "alg1_untestable": alg_untestable,
        "alg1_sound": committed <= truth,
        "alg1_exact": E_hat_alg is not None and E_hat_alg == truth,
        "alg1_abstain": E_hat_alg is None,
        # Naive
        "naive_E_hat": sorted(E_hat_naive) if E_hat_naive is not None else None,
        "naive_untestable": naive_untestable,
        "naive_sound": E_hat_naive is None or E_hat_naive <= truth,
        "naive_exact": E_hat_naive == truth,
    }


# -----------------------------------------------------------------------------
# Sweep
# -----------------------------------------------------------------------------

@dataclass
class _Aggregate:
    K: int
    alg1_sound: int = 0
    alg1_exact: int = 0
    alg1_abstain: int = 0
    alg1_untestable: int = 0
    naive_untestable: int = 0
    naive_sound: int = 0
    naive_exact: int = 0


def run_sweep(scenarios: List[Tuple[str, List[Edge]]], ns: List[int],
              K: int, seed_base: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for scenario, E_star in scenarios:
        for n in ns:
            t0 = time.perf_counter()
            agg = _Aggregate(K=K)
            for k in range(K):
                seed = (seed_base + 10 ** 7 * scenarios.index((scenario, E_star))
                        + 10 ** 4 * ns.index(n) + k)
                res = _run_trial(scenario, E_star, n, seed)
                agg.alg1_sound += int(res["alg1_sound"])
                agg.alg1_exact += int(res["alg1_exact"])
                agg.alg1_abstain += int(res["alg1_abstain"])
                agg.alg1_untestable += int(res["alg1_untestable"])
                agg.naive_untestable += int(res["naive_untestable"])
                agg.naive_sound += int(res["naive_sound"])
                agg.naive_exact += int(res["naive_exact"])
            elapsed = time.perf_counter() - t0
            rows.append({
                "scenario": scenario, "n": n, "K": K,
                "alg1_sound": agg.alg1_sound / K,
                "alg1_exact": agg.alg1_exact / K,
                "alg1_abstain": agg.alg1_abstain / K,
                "alg1_untestable": agg.alg1_untestable / K,
                "naive_untestable": agg.naive_untestable / K,
                "naive_sound": agg.naive_sound / K,
                "naive_exact": agg.naive_exact / K,
                "elapsed_s": elapsed,
            })
            print(f"  [{scenario:<13}] n={n:>6}  "
                  f"Alg1 sound/exact/abst = "
                  f"{agg.alg1_sound/K:.3f}/{agg.alg1_exact/K:.3f}/"
                  f"{agg.alg1_abstain/K:.3f}   "
                  f"Naive sound/exact = "
                  f"{agg.naive_sound/K:.3f}/{agg.naive_exact/K:.3f}   "
                  f"({elapsed:.1f}s)")
    return rows


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def _print_summary_table(rows: List[Dict[str, Any]], ns: List[int]) -> None:
    """Pretty-print a summary table at the largest n."""
    n_max = max(ns)
    sub = [r for r in rows if r["n"] == n_max]
    print()
    print(f"=== Summary at n={n_max}  (K={sub[0]['K']}) ===")
    print(f"  {'scenario':<13} | "
          f"{'Alg1 sound':>10} {'Alg1 exact':>10} {'Alg1 abstain':>12} | "
          f"{'Naive sound':>11} {'Naive exact':>11}")
    for r in sub:
        print(f"  {r['scenario']:<13} | "
              f"{r['alg1_sound']:>10.3f} {r['alg1_exact']:>10.3f} "
              f"{r['alg1_abstain']:>12.3f} | "
              f"{r['naive_sound']:>11.3f} {r['naive_exact']:>11.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interference example for Algorithm 1.")
    parser.add_argument("--K", type=int, default=200,
                        help="trials per (scenario, n) pair (default 200)")
    parser.add_argument("--ns", type=int, nargs="+",
                        default=[200, 1000, 5000, 25000])
    parser.add_argument("--seed", type=int, default=20260506)
    parser.add_argument("--out-dir",
                        default=os.path.join(HERE, "outputs"))
    args = parser.parse_args()

    print(f"Interference experiment: scenarios={[s for s,_ in SCENARIOS]}, "
          f"ns={args.ns}, K={args.K}")
    rows = run_sweep(SCENARIOS, list(args.ns), args.K, args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "module2_interference.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\nCSV -> {csv_path}")

    _print_summary_table(rows, list(args.ns))


if __name__ == "__main__":
    main()
