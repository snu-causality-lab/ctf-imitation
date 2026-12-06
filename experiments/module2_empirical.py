"""Finite-sample end-to-end study for the point-recovery rows.

Each trial estimates C1 from regime samples, estimates both population
joints from samples for C2, and learns ``P^regime(X|Z)`` from the same
regime sample. C1 uses Bonferroni-adjusted nominal thresholds over the complete CI basis. C2
selects a minimum-distance edge-value candidate only when nonparametric
bootstrap repetitions support the same unique minimizer at the requested
stability level; otherwise it abstains. The hidden SCM and true regime are
used only to generate/score data.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from itertools import product
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from ctf_intervention import (
    certify_agent_feasible_regime,
    query_ctf,
    sample_ctf,
)
from diagnostic import diagnose_or_abstain, oracle_from_samples
from regime_recovery import recover_edge_values_markovian
from soft_policy import (
    Policy,
    cpt_from_data,
    find_replay_policy_context,
    query_with_policy,
)
from module2_end_to_end import POINT_CASES


def empirical_joint(
    data: np.ndarray,
    var_order: Sequence[str],
    domains: Mapping[str, Sequence[Any]],
    *,
    smoothing: float = 0.5,
) -> Dict[Tuple[Any, ...], float]:
    """Full discrete joint with symmetric Dirichlet smoothing."""
    order = tuple(var_order)
    assignments = list(product(*[tuple(domains[v]) for v in order]))
    # Vectorized counting only: identical Cartesian cells and smoothing;
    # bootstrap draws, seeds and the statistical procedure are unchanged.
    indices = np.empty(np.asarray(data).shape, dtype=int)
    for j, v in enumerate(order):
        indices[:, j] = -1
        for k, value in enumerate(domains[v]):
            indices[np.asarray(data)[:, j] == value, j] = k
    if np.any(indices < 0):
        raise ValueError("Sample value outside declared domain")
    shape = tuple(len(domains[v]) for v in order)
    flat = np.ravel_multi_index(indices.T, shape)
    counts = np.bincount(flat, minlength=len(assignments)).astype(float) + smoothing
    return dict(zip(assignments, counts / counts.sum()))


def ci_family_size(observed_count: int) -> int:
    """Number of unordered singleton-pair CI statements in the full basis."""
    if observed_count < 2:
        return 0
    return (
        observed_count
        * (observed_count - 1)
        // 2
        * (2 ** (observed_count - 2))
    )


def _unique_best_value(
    c2: Mapping[str, Any],
    *,
    margin_tol: float = 1e-12,
) -> Optional[Mapping[Tuple[str, str], Any]]:
    if c2.get("unsupported_values"):
        return None
    ranked = sorted(
        c2["candidates"],
        key=lambda row: (
            row["distance"]["tv"],
            tuple(sorted(row["edge_values"].items())),
        ),
    )
    if not ranked:
        return None
    best = ranked[0]
    second = ranked[1] if len(ranked) > 1 else None
    if (
        second is not None
        and second["distance"]["tv"] - best["distance"]["tv"] <= margin_tol
    ):
        return None
    return best["edge_values"]


def bootstrap_stable_value(
    graph,
    edge_set,
    natural_data: np.ndarray,
    regime_data: np.ndarray,
    observed: Sequence[str],
    domains: Mapping[str, Sequence[Any]],
    *,
    rng: np.random.Generator,
    repetitions: int,
    stability_level: float,
) -> Tuple[Optional[Mapping[Tuple[str, str], Any]], float]:
    """Return a value only if the unique TV minimizer is bootstrap-stable."""
    p_natural = empirical_joint(natural_data, observed, domains)
    p_regime = empirical_joint(regime_data, observed, domains)
    base = recover_edge_values_markovian(
        graph,
        edge_set,
        p_natural,
        p_regime,
        observed,
        domains,
        tolerance=-1.0,
    )
    candidate = _unique_best_value(base)
    if candidate is None or repetitions <= 0:
        return None, 0.0

    matches = 0
    n_natural = len(natural_data)
    n_regime = len(regime_data)
    for _ in range(repetitions):
        natural_boot = natural_data[
            rng.integers(0, n_natural, size=n_natural)
        ]
        regime_boot = regime_data[
            rng.integers(0, n_regime, size=n_regime)
        ]
        c2_boot = recover_edge_values_markovian(
            graph,
            edge_set,
            empirical_joint(natural_boot, observed, domains),
            empirical_joint(regime_boot, observed, domains),
            observed,
            domains,
            tolerance=-1.0,
        )
        if _unique_best_value(c2_boot) == candidate:
            matches += 1
    support = matches / repetitions
    return (
        (candidate if support >= stability_level else None),
        support,
    )


def run_trial(
    case,
    n: int,
    seed: int,
    familywise_alpha: float,
    bootstrap_repetitions: int,
    c2_stability_level: float,
) -> Dict[str, Any]:
    scm = case.builder()
    domains = {v: tuple(scm.D[v]) for v in case.observed}
    rng_natural = np.random.default_rng(seed)
    rng_regime = np.random.default_rng(seed + 1)
    natural_data = sample_ctf(
        scm,
        n,
        user_order=case.observed,
        rng=rng_natural,
    )
    regime_data = sample_ctf(
        scm,
        n,
        ctf_intervention=case.truth,
        user_order=case.observed,
        rng=rng_regime,
    )

    family_size = ci_family_size(len(case.observed))
    per_statement_alpha = (
        familywise_alpha / family_size if family_size else familywise_alpha
    )
    sample_oracle = oracle_from_samples(
        regime_data,
        list(case.observed),
        domains,
        alpha=per_statement_alpha,
    )
    c1 = diagnose_or_abstain(scm.G, case.observed, case.candidates, sample_oracle)
    truth_edges = frozenset(case.truth)
    c1_correct = c1["E_hat"] == truth_edges
    c1_abstained = c1["E_hat"] is None
    c1_false_commit = c1["E_hat"] is not None and not c1_correct

    values_hat = None
    value_correct = False
    c2_bootstrap_support = float("nan")
    c2_abstained = False
    c2_false_commit = False
    policy = None
    reward_gap = float("nan")
    recovered_edges = c1["E_hat"]
    if recovered_edges is not None:
        values_hat, c2_bootstrap_support = bootstrap_stable_value(
            scm.G,
            recovered_edges,
            natural_data,
            regime_data,
            case.observed,
            domains,
            rng=np.random.default_rng(seed + 2),
            repetitions=bootstrap_repetitions,
            stability_level=c2_stability_level,
        )
        c2_abstained = values_hat is None
        value_correct = values_hat == dict(case.truth)
        c2_false_commit = values_hat is not None and not value_correct

    if values_hat is not None and recovered_edges is not None:
        # The simulation declares Select, Read(O), and ctf-Rand on every
        # candidate edge to be available to the imitator. This declaration is
        # an input, not inferred from the true regime or from CI data.
        certify_agent_feasible_regime(
            scm.G,
            values_hat,
            observed_variables=case.observed,
            select_available=lambda: True,
            jointly_available=lambda assignment: True,
            joint_support=lambda assignment: True,
            ctf_rand_available=lambda edge: edge in set(case.candidates),
            read_available=lambda variable: variable in set(case.observed),
        )
        Z = find_replay_policy_context(
            scm.G,
            recovered_edges,
            case.X,
            case.Y,
            candidate_Z=case.candidate_Z,
            observed=case.observed,
            pre_action_readable=case.candidate_Z,
        )
        if Z is not None:
            Z_order = tuple(sorted(Z))
            cpt = cpt_from_data(
                regime_data,
                case.observed,
                case.X,
                Z_order,
                domains,
                smoothing=0.5,
            )
            policy = Policy(case.X, Z_order, cpt)
            expert_reward = float(
                query_ctf(scm, case.Y, ctf_intervention=case.truth)[(1,)]
            )
            imitator_reward = float(
                query_with_policy(
                    scm,
                    case.Y,
                    ctf_intervention=values_hat,
                    policies=[policy],
                )[(1,)]
            )
            reward_gap = abs(expert_reward - imitator_reward)

    return {
        "c1_correct": c1_correct,
        "ci_untestable": c1["status"] == "ci_untestable",
        "c1_abstained": c1_abstained,
        "c1_false_commit": c1_false_commit,
        "value_correct": value_correct,
        "c2_abstained": c2_abstained,
        "c2_false_commit": c2_false_commit,
        "c2_bootstrap_support": c2_bootstrap_support,
        "per_statement_alpha": per_statement_alpha,
        "end_to_end_correct": c1_correct and value_correct and policy is not None,
        "reward_gap": reward_gap,
    }


def aggregate(
    case,
    n: int,
    trials: int,
    seed: int,
    familywise_alpha: float,
    bootstrap_repetitions: int,
    c2_stability_level: float,
) -> Dict[str, Any]:
    rows = [
        run_trial(
            case,
            n,
            seed + 100003 * trial,
            familywise_alpha,
            bootstrap_repetitions,
            c2_stability_level,
        )
        for trial in range(trials)
    ]
    finite_gaps = np.asarray(
        [
            row["reward_gap"]
            for row in rows
            if row["end_to_end_correct"] and np.isfinite(row["reward_gap"])
        ],
        dtype=float,
    )
    end_to_end_successes = sum(row["end_to_end_correct"] for row in rows)
    p_hat = end_to_end_successes / trials
    c1_successes = sum(row["c1_correct"] for row in rows)
    z = 1.959963984540054
    denominator = 1.0 + z * z / trials
    center = (p_hat + z * z / (2.0 * trials)) / denominator
    half_width = (
        z
        * math.sqrt(
            p_hat * (1.0 - p_hat) / trials
            + z * z / (4.0 * trials * trials)
        )
        / denominator
    )
    return {
        "case": case.name,
        "n": n,
        "trials": trials,
        "c1_accuracy": np.mean([row["c1_correct"] for row in rows]),
        "ci_untestable_rate": np.mean([row["ci_untestable"] for row in rows]),
        "c1_abstention_rate": np.mean([row["c1_abstained"] for row in rows]),
        "c1_false_commit_rate": np.mean(
            [row["c1_false_commit"] for row in rows]
        ),
        "value_accuracy": np.mean([row["value_correct"] for row in rows]),
        "value_accuracy_given_c1": (
            sum(
                row["value_correct"]
                for row in rows
                if row["c1_correct"]
            )
            / c1_successes
            if c1_successes else float("nan")
        ),
        "c2_abstention_given_c1": (
            sum(
                row["c2_abstained"]
                for row in rows
                if row["c1_correct"]
            )
            / c1_successes
            if c1_successes else float("nan")
        ),
        "mean_c2_bootstrap_support_given_c1": (
            float(np.nanmean([
                row["c2_bootstrap_support"]
                for row in rows
                if row["c1_correct"]
            ]))
            if c1_successes else float("nan")
        ),
        "c2_false_commit_rate": np.mean(
            [row["c2_false_commit"] for row in rows]
        ),
        "ci_family_size": ci_family_size(len(case.observed)),
        "per_statement_alpha": (
            familywise_alpha / ci_family_size(len(case.observed))
        ),
        "end_to_end_accuracy": np.mean([row["end_to_end_correct"] for row in rows]),
        "end_to_end_wilson_low": center - half_width,
        "end_to_end_wilson_high": center + half_width,
        "mean_reward_gap": (
            float(finite_gaps.mean()) if finite_gaps.size else float("nan")
        ),
        "std_reward_gap": (
            float(finite_gaps.std(ddof=1)) if finite_gaps.size > 1 else float("nan")
        ),
        "max_reward_gap": (
            float(finite_gaps.max()) if finite_gaps.size else float("nan")
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-sizes", nargs="+", type=int, default=[500, 2000, 10000])
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260101)
    parser.add_argument(
        "--familywise-alpha",
        type=float,
        default=0.05,
        help=(
            "nominal family-wise G^2 level, Bonferroni-divided over the "
            "complete CI basis (default: 0.05)"
        ),
    )
    parser.add_argument("--bootstrap-reps", type=int, default=100)
    parser.add_argument(
        "--c2-stability",
        type=float,
        default=0.95,
        help="minimum bootstrap support required to select a C2 value",
    )
    parser.add_argument("--out-dir", default=os.path.join(HERE, "outputs"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    results = []
    for case in POINT_CASES:
        for n in args.sample_sizes:
            row = aggregate(
                case,
                n,
                args.trials,
                args.seed,
                args.familywise_alpha,
                args.bootstrap_reps,
                args.c2_stability,
            )
            results.append(row)
            print(
                f"{case.name:<20} n={n:<6} "
                f"C1={row['c1_accuracy']:.3f} "
                f"C1false={row['c1_false_commit_rate']:.3f} "
                f"C2={row['value_accuracy']:.3f} "
                f"abstain={row['c2_abstention_given_c1']:.3f} "
                f"E2E={row['end_to_end_accuracy']:.3f} "
                f"gap={row['mean_reward_gap']:.4g}"
            )

    path = os.path.join(args.out_dir, "module2_empirical.csv")
    with open(path, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"CSV -> {path}")


if __name__ == "__main__":
    main()
