"""Driving-style domain: population comparison and finite-sample pipeline.

Reproduces the driving-domain numbers reported in the paper (main-text
table "Driving domain, population values" and the finite-sample
paragraph; appendix "Driving-domain protocol"):

    natural behavior / BC on X       .2616
    best constant do(X=c)            .2797   (c=0; c=1 gives .2793)
    policy on W (mech. replacement)  .2952
    expert (override X->W := 1)      .3192
    pipeline (C1 -> C2 -> C3)        matches expert to machine precision

All eight variables are binary and observed.  Mechanisms (maj = 3-ary
majority), root rates .40/.29/.21/.15 for R/T/V/P, grip confounder
P(U_WY=1)=.37, and noise rates .12/.08/.10/.08 for X/W/M/Y:

    X = maj(R, T, V)            ^ e_X
    W = maj(X, R^P, U_WY)       ^ e_W
    M = (W ^ T)                 ^ e_M
    Y = maj(M, U_WY, (1-X)&P)   ^ e_Y

C1 uses the algorithm's own structure at p=8: the robust single-edge
test V _||_ W decides X->W and the decisive residual statement
X _||_ Y | {R,T} separates the two residual candidate graphs; the
population run additionally asserts that this reduction agrees with the
exact full-signature comparison over the declared candidate family.
C2 selects the injected value by minimum total variation between
P^nat(w | X=a, r, p) and P^regime(w | r, p).  C3 deploys
pi(x | r, t) = P^regime(x | r, t) on top of the replicated channel.

Finite-sample protocol: each trial draws n natural and n regime samples;
the two C1 tests are G^2 tests at level alpha/2 with alpha = .05;
baselines are estimated from the same samples and scored analytically on
the hidden SCM.  Deterministic seeding: trial t uses
numpy.random.default_rng([seed, t]).

Usage:
    python experiments/module2_driving.py                      # population
    python experiments/module2_driving.py --trials 50 --n 20000
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from itertools import combinations, product
from typing import Any, Callable, Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model import CausalDiagram, StructuralCausalModel
from ctf_intervention import query_ctf, regime_pi_backdoor_admissible, sample_ctf
from diagnostic import all_ci_statements, graph_ci_signature
from soft_policy import Policy, query_with_policy


ORDER: Tuple[str, ...] = ("R", "T", "V", "P", "X", "W", "M", "Y")
EDGE = ("X", "W")
INJECTED = 1
ALPHA = 0.05

EXPECTED = {
    "natural": 0.2616,
    "best_do": 0.2797,
    "policy_on_w": 0.2952,
    "expert": 0.3192,
}


def _binary_domains(*variables: str) -> Dict[str, Tuple[int, int]]:
    return {variable: (0, 1) for variable in variables}


def _bernoulli_product(rates: Mapping[str, float]):
    def probability(assignment: Mapping[str, Any]) -> float:
        mass = 1.0
        for variable, rate in rates.items():
            value = assignment[variable]
            mass *= rate if value else 1.0 - rate
        return mass
    return probability


def _maj(a: int, b: int, c: int) -> int:
    return int(a + b + c >= 2)


def unique_driving_value(distances):
    """Return the unique binary TV minimizer and its absolute distance margin."""
    zero, one = float(distances[0]), float(distances[1])
    if not np.isfinite((zero, one)).all() or min(zero, one) < 0:
        raise ValueError("Driving TV distances must be finite and nonnegative")
    gap = abs(zero - one)
    return (None if gap <= 1e-12 else int(one < zero)), gap


def build_driving() -> StructuralCausalModel:
    graph = CausalDiagram(
        list(ORDER),
        directed_edges=[
            ("R", "X"), ("T", "X"), ("V", "X"),
            ("X", "W"), ("R", "W"), ("P", "W"),
            ("W", "M"), ("T", "M"),
            ("M", "Y"), ("X", "Y"), ("P", "Y"),
        ],
        bidirected_edges=[("W", "Y", "U_WY")],
    )
    rates = {
        "U_R": 0.40,
        "U_T": 0.29,
        "U_V": 0.21,
        "U_P": 0.15,
        "U_WY": 0.37,
        "U_X": 0.12,
        "U_W": 0.08,
        "U_M": 0.10,
        "U_Y": 0.08,
    }
    functions = {
        "R": lambda d: d["U_R"],
        "T": lambda d: d["U_T"],
        "V": lambda d: d["U_V"],
        "P": lambda d: d["U_P"],
        "X": lambda d: _maj(d["R"], d["T"], d["V"]) ^ d["U_X"],
        "W": lambda d: _maj(d["X"], d["R"] ^ d["P"], d["U_WY"]) ^ d["U_W"],
        "M": lambda d: (d["W"] ^ d["T"]) ^ d["U_M"],
        "Y": lambda d: _maj(d["M"], d["U_WY"], (1 - d["X"]) & d["P"]) ^ d["U_Y"],
    }
    domains = _binary_domains(*(set(graph.V) | set(rates)))
    return StructuralCausalModel(
        graph,
        functions,
        P_U=_bernoulli_product(rates),
        D=domains,
        more_U=set(rates) - graph.U,
        no_cache=True,
    )


# --- exact-joint helpers ------------------------------------------------------

def joint_array(dist: Mapping[Tuple[Any, ...], float]) -> np.ndarray:
    arr = np.zeros((2,) * len(ORDER))
    for assignment, mass in dist.items():
        arr[tuple(int(v) for v in assignment)] += mass
    return arr


def marginal(arr: np.ndarray, keep: Sequence[int]) -> np.ndarray:
    drop = tuple(i for i in range(arr.ndim) if i not in keep)
    reduced = arr.sum(axis=drop)
    # reorder axes to the order given in `keep`
    kept_sorted = sorted(keep)
    perm = [kept_sorted.index(i) for i in keep]
    return np.transpose(reduced, perm)


def ci_holds(arr: np.ndarray, i: int, j: int, cond: Sequence[int],
             tol: float = 1e-9) -> bool:
    """Whether variable i _||_ variable j given `cond` in the exact joint."""
    axes = list(cond) + [i, j]
    sub = marginal(arr, axes)                    # shape (2,)*len(cond) + (2, 2)
    sub = sub.reshape(-1, 2, 2)
    for stratum in sub:
        total = stratum.sum()
        if total <= tol:
            continue
        outer = np.outer(stratum.sum(axis=1), stratum.sum(axis=0)) / total
        if np.abs(stratum - outer).max() > tol:
            return False
    return True


def distribution_ci_signature(arr: np.ndarray) -> frozenset:
    """All singleton-pair CI statements (C _||_ D | S) that hold in `arr`."""
    idx = {name: k for k, name in enumerate(ORDER)}
    holds = set()
    for C, D, S in all_ci_statements(ORDER):
        if ci_holds(arr, idx[C], idx[D], tuple(sorted(idx[v] for v in S))):
            holds.add((C, D, S))
    return frozenset(holds)


# --- population quantities ----------------------------------------------------

def reward(dist: Mapping[Tuple[Any, ...], float]) -> float:
    y_index = ORDER.index("Y")
    return sum(mass for assignment, mass in dist.items()
               if int(assignment[y_index]) == 1)


def cpt_from_array(arr: np.ndarray, target: str,
                   context: Sequence[str]) -> Policy:
    t = ORDER.index(target)
    ctx = [ORDER.index(c) for c in context]
    sub = marginal(arr, list(ctx) + [t])
    sub = sub.reshape((2,) * len(ctx) + (2,))
    cpt: Dict[Tuple[Any, ...], Dict[Any, float]] = {}
    for values in product((0, 1), repeat=len(ctx)):
        row = sub[values]
        total = row.sum()
        if total <= 0:
            cpt[values] = {0: 0.5, 1: 0.5}
        else:
            cpt[values] = {0: row[0] / total, 1: row[1] / total}
    return Policy(target, tuple(context), cpt)


def population_run(scm: StructuralCausalModel,
                   full_signature: bool = True) -> Dict[str, Any]:
    p_nat = query_ctf(scm, ORDER)
    p_reg = query_ctf(scm, ORDER, ctf_intervention={EDGE: INJECTED})
    nat_arr, reg_arr = joint_array(p_nat), joint_array(p_reg)

    natural = reward(p_nat)
    expert = reward(p_reg)
    do_values = {c: query_ctf(scm, ("Y",), intervention={"X": c})[(1,)]
                 for c in (0, 1)}
    best_do = max(do_values.values())

    # mechanism-replacement baseline: pi_W(w | x, r, p) = P^regime(w | x, r, p)
    pol_w = cpt_from_array(reg_arr, "W", ("X", "R", "P"))
    policy_on_w = query_with_policy(scm, ("Y",), policies=[pol_w])[(1,)]

    # ---- C1 -----------------------------------------------------------------
    idx = {name: k for k, name in enumerate(ORDER)}
    robust_ok = ci_holds(reg_arr, idx["V"], idx["W"], ())
    decisive_dependent = not ci_holds(reg_arr, idx["X"], idx["Y"],
                                      (idx["R"], idx["T"]))
    assert robust_ok, "robust fingerprint V _||_ W must appear in the regime law"
    assert decisive_dependent, \
        "decisive statement X _||_ Y | {R,T} must FAIL (X->Y not severed)"
    # the natural law must not carry the fingerprint
    assert not ci_holds(nat_arr, idx["V"], idx["W"], ()), \
        "V _||_ W must fail in the natural law"

    if full_signature:
        # reduction agrees with the exact full-signature comparison over the
        # declared candidate family {X->W, X->Y}
        observed = distribution_ci_signature(reg_arr)
        matches = []
        for subset in ([], [("X", "W")], [("X", "Y")],
                       [("X", "W"), ("X", "Y")]):
            if graph_ci_signature(scm.G, ORDER, E_star=subset) == observed:
                matches.append(tuple(subset))
        assert matches == [(EDGE,)], \
            f"full-signature comparison must single out {{X->W}}, got {matches}"
        # the natural law must likewise be exactly faithful to G
        assert graph_ci_signature(scm.G, ORDER) \
            == distribution_ci_signature(nat_arr)

    # ---- C2 -----------------------------------------------------------------
    tv = {}
    for a in (0, 1):
        acc = 0.0
        for r, p in product((0, 1), repeat=2):
            w_nat = conditional_w(nat_arr, a=a, r=r, p=p)
            w_reg = conditional_w_regime(reg_arr, r=r, p=p)
            weight = marginal(reg_arr, [idx["R"], idx["P"]])[r, p]
            acc += weight * 0.5 * np.abs(w_nat - w_reg).sum()
        tv[a] = acc
    a_hat, _ = unique_driving_value(tv)
    assert a_hat == INJECTED, f"C2 must recover a=1, got {a_hat} (tv={tv})"

    # ---- C3 -----------------------------------------------------------------
    assert regime_pi_backdoor_admissible(scm.G, [EDGE], "X", "Y", {"R", "T"}), \
        "{R,T} must be regime-modified pi-backdoor admissible"
    pol_x = cpt_from_array(reg_arr, "X", ("R", "T"))
    deployed = query_with_policy(scm, ("Y",), ctf_intervention={EDGE: a_hat},
                                 policies=[pol_x])[(1,)]
    pipeline_gap = abs(deployed - expert)
    assert pipeline_gap < 1e-12, f"pipeline must match expert, gap={pipeline_gap}"

    return {
        "natural": natural,
        "do0": do_values[0],
        "do1": do_values[1],
        "best_do": best_do,
        "policy_on_w": policy_on_w,
        "expert": expert,
        "pipeline": deployed,
        "pipeline_gap": pipeline_gap,
    }


def conditional_w(nat_arr: np.ndarray, a: int, r: int, p: int) -> np.ndarray:
    idx = {name: k for k, name in enumerate(ORDER)}
    sub = marginal(nat_arr, [idx["X"], idx["R"], idx["P"], idx["W"]])
    row = sub[a, r, p]
    return row / row.sum()


def conditional_w_regime(reg_arr: np.ndarray, r: int, p: int) -> np.ndarray:
    idx = {name: k for k, name in enumerate(ORDER)}
    sub = marginal(reg_arr, [idx["R"], idx["P"], idx["W"]])
    row = sub[r, p]
    return row / row.sum()


# --- finite-sample protocol ---------------------------------------------------

def g2_ci_pvalue(data: np.ndarray, i: int, j: int,
                 cond: Sequence[int]) -> float:
    """G^2 (likelihood-ratio) CI test p-value for binary data columns."""
    g2, df = 0.0, 0
    if cond:
        keys = data[:, cond].dot(1 << np.arange(len(cond)))
    else:
        keys = np.zeros(len(data), dtype=int)
    for key in np.unique(keys):
        rows = data[keys == key]
        table = np.zeros((2, 2))
        np.add.at(table, (rows[:, i], rows[:, j]), 1.0)
        if (table.sum(axis=0) == 0).any() or (table.sum(axis=1) == 0).any():
            continue
        expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / table.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(table > 0, table * np.log(table / expected), 0.0)
        g2 += 2.0 * terms.sum()
        df += 1
    if df == 0:
        return float("nan")  # untestable, not independence
    return float(chi2.sf(g2, df))


def cpt_from_counts(data: np.ndarray, target: str, context: Sequence[str],
                    smoothing: float = 0.5) -> Policy:
    t = ORDER.index(target)
    ctx = [ORDER.index(c) for c in context]
    cpt: Dict[Tuple[Any, ...], Dict[Any, float]] = {}
    for values in product((0, 1), repeat=len(ctx)):
        mask = np.ones(len(data), dtype=bool)
        for axis, value in zip(ctx, values):
            mask &= data[:, axis] == value
        counts = np.array([
            (data[mask, t] == 0).sum() + smoothing,
            (data[mask, t] == 1).sum() + smoothing,
        ])
        probs = counts / counts.sum()
        cpt[values] = {0: probs[0], 1: probs[1]}
    return Policy(target, tuple(context), cpt)


def finite_sample_run(scm: StructuralCausalModel, trials: int, n: int,
                      seed: int, expert: float) -> Dict[str, Any]:
    idx = {name: k for k, name in enumerate(ORDER)}
    level = ALPHA / 2
    c1_hits = c2_hits = 0
    deployed_gaps, bc_gaps, polw_gaps = [], [], []
    fallback_gaps = []
    untestable_count = 0
    value_margins = []
    value_ties = 0

    for trial in range(trials):
        rng = np.random.default_rng([seed, trial])
        nat = sample_ctf(scm, n, user_order=ORDER, rng=rng).astype(int)
        reg = sample_ctf(scm, n, ctf_intervention={EDGE: INJECTED},
                         user_order=ORDER, rng=rng).astype(int)

        # C1: robust fingerprint accepted AND decisive residual rejected
        robust_p = g2_ci_pvalue(reg, idx["V"], idx["W"], ())
        decisive_p = g2_ci_pvalue(reg, idx["X"], idx["Y"],
                                  (idx["R"], idx["T"]))
        testable = np.isfinite(robust_p) and np.isfinite(decisive_p)
        untestable_count += int(not testable)
        c1_ok = testable and (robust_p >= level) and (decisive_p < level)
        if c1_ok:
            c1_hits += 1

        # Same-sample baselines, and a prespecified BC fallback on every
        # abstention. This augmented procedure has an unconditional score;
        # it is distinct from the original selective deployment result.
        bc = cpt_from_counts(reg, "X", ("R", "T", "V", "P"))
        bc_reward = query_with_policy(scm, ("Y",), policies=[bc])[(1,)]
        bc_gaps.append(abs(bc_reward - expert))
        pol_w = cpt_from_counts(reg, "W", ("X", "R", "P"))
        polw_reward = query_with_policy(scm, ("Y",), policies=[pol_w])[(1,)]
        polw_gaps.append(abs(polw_reward - expert))
        if not c1_ok:
            fallback_gaps.append(abs(bc_reward - expert))
            continue  # no C2 or C3 after an untestable/rejected fingerprint

        # C2: minimum total variation on smoothed conditionals
        tv = {0: 0.0, 1: 0.0}
        for a in (0, 1):
            for r, p in product((0, 1), repeat=2):
                mask_n = ((nat[:, idx["X"]] == a) & (nat[:, idx["R"]] == r)
                          & (nat[:, idx["P"]] == p))
                mask_r = (reg[:, idx["R"]] == r) & (reg[:, idx["P"]] == p)
                w_nat = np.array([
                    (nat[mask_n, idx["W"]] == 0).sum() + 0.5,
                    (nat[mask_n, idx["W"]] == 1).sum() + 0.5])
                w_reg = np.array([
                    (reg[mask_r, idx["W"]] == 0).sum() + 0.5,
                    (reg[mask_r, idx["W"]] == 1).sum() + 0.5])
                w_nat = w_nat / w_nat.sum()
                w_reg = w_reg / w_reg.sum()
                weight = mask_r.mean()
                tv[a] += weight * 0.5 * np.abs(w_nat - w_reg).sum()
        a_hat, margin = unique_driving_value(tv)
        value_margins.append(margin)
        if a_hat is None:
            value_ties += 1
            fallback_gaps.append(abs(bc_reward - expert))
            continue
        if c1_ok and a_hat == INJECTED:
            c2_hits += 1

        # Deployment uses only the data-side C1 decision and C2 estimate.
        # Equality with INJECTED is retained above solely as an accuracy metric.
        if c1_ok:
            pol_x = cpt_from_counts(reg, "X", ("R", "T"))
            deployed = query_with_policy(
                scm,
                ("Y",),
                ctf_intervention={EDGE: a_hat},
                policies=[pol_x],
            )[(1,)]
            deployed_gaps.append(abs(deployed - expert))
            fallback_gaps.append(abs(deployed - expert))

    summary = {
        "trials": trials,
        "n": n,
        "seed": seed,
        "ci_untestable_count": untestable_count,
        "c2_tie_count_given_c1": value_ties,
        "c2_min_margin_given_c1": min(value_margins, default=None),
        "fallback_policy": "BC on X given R,T,V,P without edge replay",
        "with_bc_fallback_gap_mean": float(np.mean(fallback_gaps)),
        "c1_success_rate": c1_hits / trials,
        "c1_c2_success_rate": c2_hits / trials,
        "c2_success_given_c1": c2_hits / c1_hits if c1_hits else float("nan"),
        "deployment_count": len(deployed_gaps),
        "deployed_reward_gap_mean": (
            float(np.mean(deployed_gaps)) if deployed_gaps else float("nan")
        ),
        "deployed_reward_gap_std": (
            float(np.std(deployed_gaps, ddof=1))
            if len(deployed_gaps) > 1 else float("nan")
        ),
        "bc_gap_mean": float(np.mean(bc_gaps)),
        "policy_on_w_gap_mean": float(np.mean(polw_gaps)),
    }
    print(f"\nfinite-sample: trials={trials} n={n} seed={seed}")
    print(f"  C1 success rate           {summary['c1_success_rate']:.2f}")
    print(f"  C1&C2 success rate        {summary['c1_c2_success_rate']:.2f}")
    print(f"  C2 success given C1       {summary['c2_success_given_c1']:.2f}")
    print(f"  C1-triggered deployments  {summary['deployment_count']}/{trials}")
    print(
        "  deployed reward gap mean  "
        f"{summary['deployed_reward_gap_mean']:.2e}"
    )
    print(f"  BC baseline gap mean      {summary['bc_gap_mean']:.3f}")
    print(
        "  policy-on-W gap mean      "
        f"{summary['policy_on_w_gap_mean']:.3f}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=0,
                        help="finite-sample trials (0 = population only)")
    parser.add_argument("--n", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260101)
    parser.add_argument("--out-dir", default=os.path.join(HERE, "outputs"))
    parser.add_argument("--skip-full-signature", action="store_true",
                        help="skip the exact 1792-statement comparison")
    args = parser.parse_args()

    scm = build_driving()
    results = population_run(scm, full_signature=not args.skip_full_signature)

    print("population values (paper: .2616 / .2797 / .2952 / .3192)")
    print(f"  natural / BC on X         {results['natural']:.4f}")
    print(f"  do(X=0), do(X=1)          {results['do0']:.4f}, {results['do1']:.4f}")
    print(f"  policy on W               {results['policy_on_w']:.4f}")
    print(f"  expert (X->W := 1)        {results['expert']:.4f}")
    print(f"  pipeline                  {results['pipeline']:.4f}"
          f"  (gap {results['pipeline_gap']:.2e})")
    for key, target in EXPECTED.items():
        value = results[key]
        assert abs(value - target) < 5e-5, \
            f"{key}: computed {value:.6f} != paper {target:.4f}"
    print("all reference population values match to 4 decimals")

    finite_summary = None
    if args.trials > 0:
        finite_summary = finite_sample_run(
            scm,
            args.trials,
            args.n,
            args.seed,
            results["expert"],
        )

    os.makedirs(args.out_dir, exist_ok=True)
    population_path = os.path.join(
        args.out_dir,
        "module2_driving_population.csv",
    )
    with open(population_path, "w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("metric", "value"))
        for key, value in results.items():
            writer.writerow((key, value))
    print(f"population CSV -> {population_path}")

    if finite_summary is not None:
        finite_path = os.path.join(
            args.out_dir,
            "module2_driving_finite_sample.csv",
        )
        with open(finite_path, "w", newline="") as output:
            writer = csv.DictWriter(
                output,
                fieldnames=list(finite_summary),
            )
            writer.writeheader()
            writer.writerow(finite_summary)
        print(f"finite-sample CSV -> {finite_path}")


if __name__ == "__main__":
    main()
