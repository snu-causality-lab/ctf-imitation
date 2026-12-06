"""Sample-complexity sweep for `diagnose()` (paper Algorithm 1).

For a fixed graph and a known true modified edge set $E^*$, we
  1. draw a random binary SCM,
  2. sample n regime trajectories under ctf-Rand(E^*, a^*),
  3. run diagnose() with the G^2-based oracle from the samples,
  4. record whether the recovered \\hat{E}^* equals the true E^*.

Aggregating across K trials per (graph, n) gives the empirical recovery
accuracy of Algorithm 1 as a function of sample size.

Usage
-----
  python experiments/module2_diagnosis_sample.py
  python experiments/module2_diagnosis_sample.py --case teleop --K 30 \
                                                 --ns 200 1000 5000 25000
"""
from __future__ import annotations
import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402

from model import CausalDiagram  # noqa: E402
from model_utils import random_scm  # noqa: E402
from ctf_intervention import sample_ctf  # noqa: E402
from diagnostic import all_ci_statements, diagnose_or_abstain, oracle_from_samples  # noqa: E402


Edge = Tuple[str, str]


# -----------------------------------------------------------------------------
# Cases
# -----------------------------------------------------------------------------

@dataclass
class Case:
    name: str
    graph: CausalDiagram
    O: List[str]
    candidate_edges: List[Edge]
    true_E_star: List[Edge]
    a_prime: Dict[Edge, Any]


def _teleop_case() -> Case:
    """Tele-op: candidate set includes 1 modified + 2 unmodified edges,
    so diagnose must (a) accept (X,W) and (b) reject (Z,X), (Z,W).
    """
    G = CausalDiagram(
        ["Z", "X", "W", "Y"],
        directed_edges=[
            ("Z", "X"), ("Z", "W"), ("Z", "Y"),
            ("X", "Y"), ("X", "W"), ("W", "Y"),
        ],
    )
    return Case(
        name="teleop",
        graph=G,
        O=["Z", "X", "W", "Y"],
        candidate_edges=[("X", "W"), ("Z", "X"), ("Z", "W")],
        true_E_star=[("X", "W")],
        a_prime={("X", "W"): 1},
    )


def _insufficiency_case() -> Case:
    """Strict-separation witness: candidate set adds non-modified observed edges
    so diagnose must accept (L,W) (latent endpoint, indirect test) and
    reject (Z1,X), (X,W).
    """
    G = CausalDiagram(
        ["Z1", "Z2", "X", "L", "W", "Y"],
        directed_edges=[
            ("Z1", "X"), ("Z1", "L"), ("Z2", "W"), ("Z2", "Y"),
            ("L", "X"), ("L", "W"), ("X", "W"), ("X", "Y"), ("W", "Y"),
        ],
        bidirected_edges=[("Z1", "Z2", "U_12")],
    )
    return Case(
        name="insufficiency",
        graph=G,
        O=["Z1", "Z2", "X", "W"],   # L, Y latent
        candidate_edges=[("L", "W"), ("Z1", "X"), ("X", "W")],
        true_E_star=[("L", "W")],
        a_prime={("L", "W"): 1},
    )


CASES = {
    "teleop": _teleop_case,
    "insufficiency": _insufficiency_case,
}


# -----------------------------------------------------------------------------
# Per-trial driver
# -----------------------------------------------------------------------------

def _sample_data(case: Case, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample n regime trajectories under ctf-Rand(E*, a'); return only
    the columns indexed by case.O.
    """
    ctf = {(a, b): case.a_prime[(a, b)] for (a, b) in case.true_E_star}
    var_order = list(case.graph.causal_order())
    arr = sample_ctf(scm=_SCM_FOR_RNG[case.name], size=n,
                     ctf_intervention=ctf, user_order=var_order, rng=rng)
    cols = [var_order.index(v) for v in case.O]
    return arr[:, cols]


EFFECT_THRESHOLD = 0.10  # match module2_empirical.py
MAX_REJECTION_TRIES = 500


def _expert_effect(scm, case: Case) -> float:
    """|E[Y_{X*^E}] - E[Y]| via analytic enumeration."""
    from ctf_intervention import query_ctf
    ctf = {(a, b): case.a_prime[(a, b)] for (a, b) in case.true_E_star}
    p_regime = query_ctf(scm=scm, outcome="Y", condition={},
                         intervention={}, ctf_intervention=ctf)
    p_natural = query_ctf(scm=scm, outcome="Y", condition={},
                          intervention={}, ctf_intervention=None)
    return abs(p_regime[(1,)] - p_natural[(1,)])


def _build_scm(case: Case, np_seed: int):
    """Rejection-sampled random SCM with non-degenerate expert effect.
    Uses random_scm for both cases so the bidirected edge in the
    insufficiency graph is realised by a random shared exogenous bit
    (not the deterministic Z_1=Z_2 used in the prop:insufficiency
    witness, which would make the G^2 test on Z_1|Z_2 strata degenerate).
    """
    np.random.seed(np_seed)
    best, best_eff = None, -1.0
    for _ in range(MAX_REJECTION_TRIES):
        scm = random_scm(case.graph)
        eff = _expert_effect(scm, case)
        if eff > best_eff:
            best, best_eff = scm, eff
        if eff >= EFFECT_THRESHOLD:
            return scm
    return best


def _run_trial(
    case: Case,
    n: int,
    seed: int,
    familywise_alpha: float,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    scm = _build_scm(case, np_seed=seed)
    _SCM_FOR_RNG[case.name] = scm

    data = _sample_data(case, n, rng)
    domains = {v: (0, 1) for v in case.O}
    basis_size = len(all_ci_statements(case.O))
    oracle = oracle_from_samples(
        data,
        case.O,
        domains,
        alpha=familywise_alpha / basis_size,
    )

    out = diagnose_or_abstain(case.graph, case.O, case.candidate_edges, oracle)
    hat = out["E_hat"]
    truth = frozenset(tuple(e) for e in case.true_E_star)
    return {"correct": hat == truth,
            "E_hat": sorted(hat) if hat is not None else None,
            "ci_untestable": out["status"] == "ci_untestable",
            "U": sorted(out["U_undiag"]) if out["U_undiag"] is not None else None}


# Module-level scratch slot so _sample_data can read the SCM built per trial.
_SCM_FOR_RNG: Dict[str, Any] = {}


# -----------------------------------------------------------------------------
# Sweep
# -----------------------------------------------------------------------------

def run_sweep(
    cases: List[Case],
    ns: List[int],
    K: int,
    seed_base: int,
    familywise_alpha: float,
              ) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for case in cases:
        for n in ns:
            t0 = time.perf_counter()
            n_correct = 0
            n_untestable = 0
            for k in range(K):
                seed = seed_base + 10 ** 6 * ns.index(n) + k
                res = _run_trial(case, n, seed, familywise_alpha)
                if res["correct"]:
                    n_correct += 1
                n_untestable += int(res["ci_untestable"])
            elapsed = time.perf_counter() - t0
            acc = n_correct / K
            rows.append({
                "case": case.name, "n": n, "K": K,
                "n_correct": n_correct, "accuracy": acc,
                "ci_untestable_count": n_untestable,
                "elapsed_s": elapsed,
            })
            print(f"  [{case.name:<14}] n={n:>6}  K={K:>3}  "
                  f"acc={acc:.3f}  ({elapsed:.1f}s)")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sample-complexity sweep for diagnose() (Alg 1).")
    parser.add_argument("--case", choices=list(CASES) + ["all"], default="all")
    parser.add_argument("--K", type=int, default=50,
                        help="trials per (case, n) pair (default 50)")
    parser.add_argument("--ns", type=int, nargs="+",
                        default=[200, 1000, 5000, 25000],
                        help="sample sizes to sweep")
    parser.add_argument("--seed", type=int, default=20260501)
    parser.add_argument("--familywise-alpha", type=float, default=0.05)
    parser.add_argument("--out-dir",
                        default=os.path.join(HERE, "outputs"))
    args = parser.parse_args()

    keys = list(CASES) if args.case == "all" else [args.case]
    cases = [CASES[k]() for k in keys]
    print(f"Sample-complexity sweep: cases={keys}, ns={args.ns}, K={args.K}")
    rows = run_sweep(
        cases,
        list(args.ns),
        args.K,
        args.seed,
        args.familywise_alpha,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "module2_diagnosis_sample.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\nCSV -> {csv_path}")

    png_path = os.path.join(args.out_dir, "module2_diagnosis_sample.png")
    _plot_accuracy(rows, png_path, K=args.K)
    print(f"Plot -> {png_path}")


def _plot_accuracy(rows: List[Dict[str, Any]], png_path: str, K: int) -> None:
    """Accuracy-vs-n plot, one curve per case, with Wilson-score 95 % CIs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_case: Dict[str, List[Tuple[int, float, int]]] = {}
    for r in rows:
        by_case.setdefault(r["case"], []).append(
            (int(r["n"]), float(r["accuracy"]), int(r["n_correct"])))
    for c in by_case:
        by_case[c].sort()

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for case, pts in by_case.items():
        ns = [p[0] for p in pts]
        accs = [p[1] for p in pts]
        # Wilson-score 95% CI half-widths.
        z = 1.96
        lo, hi = [], []
        for (_, acc, nc) in pts:
            denom = 1 + z * z / K
            centre = (acc + z * z / (2 * K)) / denom
            half = z * ((acc * (1 - acc) / K + z * z / (4 * K * K)) ** 0.5) / denom
            lo.append(centre - half)
            hi.append(centre + half)
        err_lo = [a - l for a, l in zip(accs, lo)]
        err_hi = [h - a for h, a in zip(hi, accs)]
        ax.errorbar(ns, accs, yerr=[err_lo, err_hi], marker="o",
                    capsize=3, label=case, linewidth=1.4)

    ax.set_xscale("log")
    ax.set_xlabel("samples per trial (n)")
    ax.set_ylabel(r"diagnosis accuracy ($\hat{E}^* = E^*$)")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title(f"Sample complexity of Algorithm 1   ({K} random SCMs per point)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(png_path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
