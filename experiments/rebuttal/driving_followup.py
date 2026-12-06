"""Retain every driving trial and evaluate an explicit BC fallback on abstention."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import t


def direct_reward(policy=None, edges=None):
    """Integrate the paper's binary circuit independently of the submitted SCM evaluator."""
    edges = edges or {}
    if policy is not None and policy.X not in ("X", "W"):
        raise ValueError("This driving scorer supports policies on X or W")
    total = 0.0
    for r, traffic, visibility, pedestrian, grip in product((0, 1), repeat=5):
        roots = dict(zip(("R", "T", "V", "P", "U"), (r, traffic, visibility, pedestrian, grip)))
        mass = math.prod(rate if value else 1 - rate for value, rate in
                         zip(roots.values(), (.40, .29, .21, .15, .37)))
        px = .88 if r + traffic + visibility >= 2 else .12
        if policy is not None and policy.X == "X":
            px = policy.prob(1, tuple(roots[z] for z in policy.Z))
        for x in (0, 1):
            values = dict(roots, X=x)
            w_input = edges.get(("X", "W"), x)
            pw = .92 if w_input + (r ^ pedestrian) + grip >= 2 else .08
            if policy is not None and policy.X == "W":
                pw = policy.prob(1, tuple(values[z] for z in policy.Z))
            for w, margin in product((0, 1), repeat=2):
                pm = .90 if w ^ traffic else .10
                y_input = edges.get(("X", "Y"), x)
                py = .92 if margin + grip + ((1 - y_input) & pedestrian) >= 2 else .08
                total += mass * (px if x else 1 - px) * (pw if w else 1 - pw) * (pm if margin else 1 - pm) * py
    if not -1e-12 <= total <= 1 + 1e-12:
        raise ValueError("Invalid exact reward")
    return total


def estimate(d, natural, regime, diagnostics=None):
    """The submitted driving estimator, with the two CI outcomes retained."""
    idx = {name: k for k, name in enumerate(d.ORDER)}
    robust_p = d.g2_ci_pvalue(regime, idx["V"], idx["W"], ())
    decisive_p = d.g2_ci_pvalue(regime, idx["X"], idx["Y"], (idx["R"], idx["T"]))
    if not all(math.isfinite(p) for p in (robust_p, decisive_p)):
        return False, None, robust_p, decisive_p
    deploy = robust_p >= d.ALPHA / 2 and decisive_p < d.ALPHA / 2
    distances = {}
    for a in (0, 1):
        distances[a] = 0.0
        for r, p in product((0, 1), repeat=2):
            mask_n = (natural[:, idx["X"]] == a) & (natural[:, idx["R"]] == r) & (natural[:, idx["P"]] == p)
            mask_r = (regime[:, idx["R"]] == r) & (regime[:, idx["P"]] == p)
            nat = np.bincount(natural[mask_n, idx["W"]], minlength=2) + .5
            reg = np.bincount(regime[mask_r, idx["W"]], minlength=2) + .5
            distances[a] += mask_r.mean() * .5 * np.abs(nat / nat.sum() - reg / reg.sum()).sum()
    selected, margin = d.unique_driving_value(distances)
    if diagnostics is not None:
        diagnostics.update(c1_gate=int(deploy), c2_tv_margin=margin, c2_tie=int(selected is None))
    return bool(deploy and selected is not None), selected, robust_p, decisive_p


def mean_interval(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return None
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    half = float(t.ppf(.975, len(values) - 1) * sd / math.sqrt(len(values))) if len(values) > 1 else 0.0
    return {"mean": mean, "sd": sd, "ci95_t": [mean - half, mean + half], "n": len(values)}


def wilson(hits, count):
    if count == 0:
        return {"count": 0, "n": 0, "rate": None, "ci95_wilson": None}
    z = 1.959963984540054
    p = hits / count
    center = (p + z * z / (2 * count)) / (1 + z * z / count)
    half = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / (1 + z * z / count)
    return {"count": int(hits), "n": count, "rate": p, "ci95_wilson": [center - half, center + half]}


def run(d, scm, n, trials, seed, output):
    expert = direct_reward(edges={d.EDGE: d.INJECTED})
    rows = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = None
        for trial in range(trials):
            rng = np.random.default_rng([seed, trial])
            natural = d.sample_ctf(scm, n, user_order=d.ORDER, rng=rng).astype(int)
            regime = d.sample_ctf(scm, n, ctf_intervention={d.EDGE: d.INJECTED}, user_order=d.ORDER, rng=rng).astype(int)
            diagnostics = {"c1_gate": 0, "c2_tv_margin": None, "c2_tie": None}
            deploy, selected, robust_p, decisive_p = estimate(d, natural, regime, diagnostics)
            bc = d.cpt_from_counts(regime, "X", ("R", "T", "V", "P"))
            polw = d.cpt_from_counts(regime, "W", ("X", "R", "P"))
            bc_reward, w_reward = direct_reward(bc), direct_reward(polw)
            deployed = direct_reward(d.cpt_from_counts(regime, "X", ("R", "T")), {d.EDGE: selected}) if deploy else None
            fallback = deployed if deploy else bc_reward
            row = {"test_id": f"driving:{seed}:{n}:{trial}", "n": n, "trial": trial,
                   "deploy": int(deploy), "c2_selected": selected,
                   "ci_untestable": int(not all(math.isfinite(p) for p in (robust_p, decisive_p))),
                   "robust_p": robust_p, "decisive_p": decisive_p,
                   "expert_reward": expert, "deployed_reward": deployed,
                   "conditional_gap": abs(deployed - expert) if deploy else None,
                   "bc_reward": bc_reward, "w_reward": w_reward,
                   "bc_gap": abs(bc_reward - expert), "w_gap": abs(w_reward - expert),
                   "bc_fallback_reward": fallback, "bc_fallback_gap": abs(fallback - expert), **diagnostics}
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            rows.append(row)
    assert len({r["test_id"] for r in rows}) == trials
    hits = sum(r["deploy"] for r in rows)
    summary = {"n": n, "trials": trials, "seed": seed,
               "deployment": wilson(hits, trials),
               "c1_c2_success": wilson(sum(r["deploy"] and r["c2_selected"] == d.INJECTED for r in rows), trials),
               "ci_untestable_count": sum(r["ci_untestable"] for r in rows),
               "robust_true_null_rejection": wilson(sum(r["robust_p"] < d.ALPHA / 2 for r in rows), sum(math.isfinite(r["robust_p"]) for r in rows)),
               "decisive_false_null_acceptance": wilson(sum(r["decisive_p"] >= d.ALPHA / 2 for r in rows), sum(math.isfinite(r["decisive_p"]) for r in rows)),
               "conditional_gap": mean_interval([r["conditional_gap"] for r in rows if r["deploy"]]),
               "bc_gap": mean_interval([r["bc_gap"] for r in rows]),
               "w_gap": mean_interval([r["w_gap"] for r in rows]),
               "bc_fallback_gap": mean_interval([r["bc_fallback_gap"] for r in rows]),
               "paired_w_gap_minus_bc_fallback_gap": mean_interval([r["w_gap"] - r["bc_fallback_gap"] for r in rows]),
               "abstentions": [r for r in rows if not r["deploy"]]}
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return summary


def self_check(d, scm, out_dir):
    population = d.population_run(scm, full_signature=True)
    for key, actual in (("natural", direct_reward()), ("expert", direct_reward(edges={d.EDGE: d.INJECTED}))):
        assert abs(population[key] - actual) < 1e-12, (key, population[key], actual)
    rng = np.random.default_rng(20261025)
    for target, context in (("X", ("R", "T")), ("W", ("X", "R", "P"))):
        cpt = {}
        for z in product((0, 1), repeat=len(context)):
            probability = float(rng.uniform(.05, .95))
            cpt[z] = {0: 1 - probability, 1: probability}
        policy = d.Policy(target, context, cpt)
        for edges in ({}, {d.EDGE: 0}, {d.EDGE: 1}):
            reference = d.query_with_policy(scm, ("Y",), ctf_intervention=edges, policies=[policy])[(1,)]
            assert abs(reference - direct_reward(policy, edges)) < 1e-12, (target, edges)
    reference = d.finite_sample_run(scm, 3, 1000, 7, population["expert"])
    measured = run(d, scm, 1000, 3, 7, out_dir / "self_check.csv")
    assert measured["deployment"]["count"] == reference["deployment_count"]
    for new, old in (("conditional_gap", "deployed_reward_gap_mean"), ("bc_gap", "bc_gap_mean"), ("w_gap", "policy_on_w_gap_mean")):
        assert abs(measured[new]["mean"] - reference[old]) < 1e-12, (new, old)
    print("DRIVING_SELF_CHECK_PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--n", nargs="+", type=int, default=[20000])
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260101)
    args = parser.parse_args()
    if args.trials < 2 or any(n < 10 for n in args.n):
        parser.error("Use at least two trials and ten observations")
    sys.path.insert(0, str(args.source / "experiments"))
    import module2_driving as d
    scm = d.build_driving()
    if args.self_check:
        self_check(d, scm, args.out_dir)
        return
    for n in args.n:
        run(d, scm, n, args.trials, args.seed, args.out_dir / f"driving_n{n}_seed{args.seed}.csv")


if __name__ == "__main__":
    main()
