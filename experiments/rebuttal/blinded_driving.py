"""Evaluate two driving CI tests and a W-only replay rule on four blinded targets."""
import argparse
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "experiments" / "followup"))
from common import conditional, draw_counts, g2, graph_ci_signature, independent, margin, tensor
from run_existing import driving_value
import module2_driving as driving
from driving_followup import direct_reward

W_EDGE = ("X", "W")
Y_EDGE = ("X", "Y")
TARGETS = {"none": (), "W": (W_EDGE,), "Y": (Y_EDGE,), "both": (W_EDGE, Y_EDGE)}
TESTS = (("V", "W", frozenset()), ("X", "Y", frozenset(("R", "T"))))
INDICES = tuple((driving.ORDER.index(i), driving.ORDER.index(j),
                 tuple(driving.ORDER.index(k) for k in sorted(s))) for i, j, s in TESTS)
GRAPH_REFERENCE = {"none": (False, False), "W": (True, False),
                   "Y": (False, False), "both": (True, True)}
SEED = 20261202


def prepare():
    scm = driving.build_driving()
    laws, rewards, predictions = {}, {}, {}
    for name, edges in TARGETS.items():
        installed = dict.fromkeys(edges, 1)
        joint = driving.query_ctf(scm, driving.ORDER, ctf_intervention=installed)
        laws[name] = tensor(joint, driving.ORDER, scm.D)
        graph_signature = graph_ci_signature(scm.G, driving.ORDER, edges, TESTS)
        predictions[name] = tuple(test in graph_signature for test in TESTS)
        population = tuple(independent(laws[name], *test) for test in INDICES)
        assert predictions[name] == population == GRAPH_REFERENCE[name], (name, population)
        rewards[name] = direct_reward(edges=installed)
        assert abs(rewards[name] - margin(laws[name], (7,))[1]) < 1e-12
    return laws, rewards, predictions


def estimate(natural, demo, predictions):
    p_values = tuple(g2(demo, *test)[0] for test in INDICES)
    if all(np.isfinite(p_values)):
        signature = tuple(p >= .025 for p in p_values)
        family = tuple(name for name, pattern in predictions.items() if signature == pattern)
        status = "singleton" if len(family) == 1 else "ambiguous" if family else "empty"
    else:
        family, status = (), "untestable"
    replay = family == ("W",)
    value = driving_value(natural, demo)[0] if replay else None
    context = ("R", "T") if replay else ("R", "T", "V", "P")
    policy = fit_policy(demo, context)
    baseline = fit_policy(demo, ("R", "T", "V", "P")) if replay else policy
    return family, status, p_values, value, policy, baseline


def fit_policy(counts, context):
    rows = conditional(counts, 4, tuple(driving.ORDER.index(x) for x in context))
    cpt = {z: {a: rows[z + (a,)] for a in (0, 1)}
           for z in product((0, 1), repeat=len(context))}
    return driving.Policy("X", context, cpt)


def evaluate():
    laws, experts, predictions = prepare()
    rows = []
    for n in (1000, 20000):
        schedule = np.repeat(list(TARGETS), 100)
        np.random.default_rng([SEED, n, 0]).shuffle(schedule)
        for index, truth in enumerate(schedule):
            rng = np.random.default_rng([SEED, n, index + 1])
            natural = draw_counts(laws["none"], n, rng)
            demo = draw_counts(laws[truth], n, rng)
            family, status, p_values, value, policy, baseline = estimate(natural, demo, predictions)
            bc = direct_reward(baseline)
            achieved = direct_reward(policy, {W_EDGE: value}) if value is not None else bc
            correct = status == "singleton" and truth in family
            wrong = status == "singleton" and truth not in family
            rows.append(dict(n=n, trial=index, truth=truth, p_v_w=p_values[0], p_x_y_rt=p_values[1],
                             family="|".join(family), status=status, correct_singleton=int(correct),
                             false_singleton=int(wrong), replay=int(value is not None), estimated_value=value,
                             wrong_replay=int(value is not None and (truth != "W" or value != 1)),
                             expert_reward=experts[truth], reward=achieved, bc_reward=bc,
                             gap=abs(achieved-experts[truth]), bc_gap=abs(bc-experts[truth])))
    return rows


def summarize(rows):
    result = []
    for n in (1000, 20000):
        for arm in (*TARGETS, "all"):
            group = [r for r in rows if r["n"] == n and (arm == "all" or r["truth"] == arm)]
            assert len(group) == (400 if arm == "all" else 100)
            stats = {key: sum(r[key] for r in group)
                     for key in ("correct_singleton", "false_singleton", "replay", "wrong_replay")}
            stats.update({state: sum(r["status"] == state for r in group)
                          for state in ("ambiguous", "empty", "untestable")})
            assert sum(stats[k] for k in ("correct_singleton", "false_singleton", "ambiguous", "empty", "untestable")) == len(group)
            result.append(dict(n=n, truth=arm, trials=len(group), **stats,
                               mean_gap=np.mean([r["gap"] for r in group]),
                               mean_bc_gap=np.mean([r["bc_gap"] for r in group])))
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = evaluate()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "blinded_driving_trials.csv", rows)
    write_csv(args.out_dir / "blinded_driving_summary.csv", summarize(rows))
