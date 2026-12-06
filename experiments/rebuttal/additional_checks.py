"""Direct pi-backdoor baseline, effect calibration, and exact theorem-scope checks."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

from driving_followup import direct_reward, mean_interval, wilson


def original_graph_baseline(d, out):
    scm = d.build_driving()
    assert d.regime_pi_backdoor_admissible(scm.G, [], "X", "Y", {"R", "T"})
    expert = direct_reward(edges={d.EDGE: d.INJECTED})
    rows = []
    for trial in range(50):
        rng = np.random.default_rng([20260101, trial])
        d.sample_ctf(scm, 20000, user_order=d.ORDER, rng=rng)
        regime = d.sample_ctf(scm, 20000, ctf_intervention={d.EDGE: d.INJECTED}, user_order=d.ORDER, rng=rng).astype(int)
        policy = d.cpt_from_counts(regime, "X", ("R", "T"))
        reward = direct_reward(policy)
        rows.append({"trial": trial, "reward": reward, "gap": abs(reward - expert)})
    with (out / "ordinary_pi_backdoor.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader(); writer.writerows(rows)
    return {"n": 20000, "trials": 50, "seed": 20260101,
            "context": ["R", "T"], "regime_replay": False,
            "gap": mean_interval([r["gap"] for r in rows])}


def witness_reward(policy, retained):
    """Independent integration of the faithful witness's published circuit."""
    total = 0.0
    for z1, z2, x, w in product((0, 1), repeat=4):
        pz = .37 if z1 == z2 else .13
        px = policy.prob(x, (z1,))
        pw1 = .9 if x ^ retained ^ z2 else .1
        py1 = .9 if w ^ (x & z2) else .1
        total += pz * px * (pw1 if w else 1 - pw1) * py1
    return total


def calibration(out):
    import module2_nondegenerate_witness as w
    from ctf_intervention import query_ctf, regime_pi_backdoor_admissible
    from soft_policy import Policy, cpt_from_distribution, query_with_policy
    scm = w.build_nondegenerate_witness()
    order = w.OBSERVED
    domains = {v: (0, 1) for v in order}
    assert regime_pi_backdoor_admissible(scm.G, [("L", "W")], "X", "Y", {"Z1"})
    atoms = list(product((0, 1), repeat=4))
    laws = [query_ctf(scm, order, ctf_intervention={("L", "W"): a}) for a in (0, 1)]
    probabilities = [np.asarray([law[atom] for atom in atoms]) for law in laws]
    expert = query_ctf(scm, ("Y",), ctf_intervention={("L", "W"): 0})[(1,)]
    cpt = cpt_from_distribution(laws[0], order, "X", ("Z1",), domains)
    population_reward = witness_reward(Policy("X", ("Z1",), cpt), 0)
    assert abs(population_reward - expert) < 1e-12
    # An implementation cross-check of the separate exact circuit scorer.
    random_policy = Policy("X", ("Z1",), {(0,): {0: .27, 1: .73}, (1,): {0: .84, 1: .16}})
    for a in (0, 1):
        reference = query_with_policy(scm, ("Y",), ctf_intervention={("L", "W"): a}, policies=[random_policy])[(1,)]
        assert abs(reference - witness_reward(random_policy, a)) < 1e-12
    rows, summaries = [], []
    for n in (20, 100, 1000):
        group = []
        for trial in range(200):
            rng = np.random.default_rng([20261025, n, trial])
            target = rng.multinomial(n, probabilities[0]) / n
            permutation = rng.permutation(2)
            observations = [rng.multinomial(n, probabilities[a]) / n for a in permutation]
            selected_knob = int(np.argmin([np.abs(law - target).sum() for law in observations]))
            retained = int(permutation[selected_knob])
            counts = {z: np.full(2, .5) for z in (0, 1)}
            for atom, mass in zip(atoms, target):
                counts[atom[0]][atom[2]] += mass * n
            policy = Policy("X", ("Z1",), {(z,): {x: float(counts[z][x] / counts[z].sum()) for x in (0, 1)} for z in (0, 1)})
            reward = witness_reward(policy, retained)
            row = {"test_id": f"calibration:{n}:{trial}", "n": n, "trial": trial,
                   "selected_knob": selected_knob, "true_effect_selected": int(retained == 0),
                   "reward": reward, "gap": abs(reward - expert)}
            group.append(row); rows.append(row)
        summaries.append({"n_per_target_and_candidate": n, "trials": len(group),
                          "correct_effect_selection": wilson(sum(r["true_effect_selected"] for r in group), len(group)),
                          "gap": mean_interval([r["gap"] for r in group])})
    with (out / "calibration.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader(); writer.writerows(rows)
    assert len({r["test_id"] for r in rows}) == 600
    return {"expert_reward": expert, "population_reward": population_reward,
            "observed_variables": list(order), "reward_observed_by_estimator": False,
            "candidate_l1_distance": float(np.abs(probabilities[0] - probabilities[1]).sum()),
            "interpretation": "Selection of an executable effect-equivalent setting, not identification of a latent symbolic label. Finite-sample TV minimization is an estimator, not the theorem's exact equality premise.",
            "results": summaries}


def theorem_scope():
    from model import CausalDiagram, StructuralCausalModel
    from ctf_intervention import query_ctf, regime_pi_backdoor_admissible
    from soft_policy import Policy, query_with_policy
    graph = CausalDiagram(["X", "W", "Y"], directed_edges=[("X", "W"), ("W", "Y")], bidirected_edges=[("X", "Y", "U")])
    rates = {"U": .5, "N_W": .1, "N_Y": .1}
    scm = StructuralCausalModel(graph, {"X": lambda d: d["U"], "W": lambda d: d["X"] ^ d["N_W"], "Y": lambda d: d["W"] ^ d["U"] ^ d["N_Y"]},
                               P_U=lambda d: np.prod([rate if d[u] else 1-rate for u,rate in rates.items()]),
                               D={v: (0,1) for v in set(graph.V) | set(rates)}, more_U=set(rates)-graph.U, no_cache=True)
    edge = ("X", "W")
    natural = query_ctf(scm, ("X", "W"))
    regime = query_ctf(scm, ("X", "W"), ctf_intervention={edge: 0})
    assert np.isclose(sum(p for (x,w),p in regime.items() if w == 1), .1)
    assert min(natural.values()) > 0 and min(regime.values()) > 0
    for z in (set(), {"W"}):
        assert not regime_pi_backdoor_admissible(graph, [edge], "X", "Y", z)
    rewards = []
    for actions in product((0,1), repeat=2):
        policy = Policy("X", ("W",), {(w,): {0: float(actions[w] == 0), 1: float(actions[w] == 1)} for w in (0,1)})
        rewards.append(query_with_policy(scm, ("Y",), ctf_intervention={edge: 0}, policies=[policy])[(1,)])
    assert max(abs(value - .5) for value in rewards) < 1e-12
    return {"graph": "X->W->Y, X<->Y; O={X,W}; installed regime X->W:=0",
            "natural_observed": {str(k):v for k,v in natural.items()},
            "regime_observed": {str(k):v for k,v in regime.items()},
            "edge_uniqueness": "Empty regime cannot change the natural law; only candidate edge is X->W.",
            "value_uniqueness": "P(W_a=1)=Pnat(W=1|X=a) is .1 at a=0 and .9 at a=1.",
            "pi_backdoor_exists": False, "policy_rewards": rewards,
            "graph_uniform_argument": "After deleting X->W, X has no directed path to Y. Replacing its mechanism cannot affect Y in any compatible SCM, so even a constant policy functional preserves reward. The direct X<->Y edge blocks pi-backdoor admissibility for both allowed contexts.",
            "conclusion": "R1 and R2 hold and graph-uniform replay is possible, but R3 is false. Theorem 15's unconditional necessity claim therefore needs restriction or removal."}


def witness_table():
    import module2_end_to_end as e
    import module2_nondegenerate_witness as w
    from ctf_intervention import query_ctf
    from soft_policy import query_with_policy
    old = e.build_insufficiency()
    expert = query_ctf(old, ("Y",), ctf_intervention={("L", "W"): 1})[(1,)]
    rewards = [query_with_policy(old, ("Y",), policies=[w.deterministic_policy(actions)])[(1,)] for actions in product((0,1), repeat=4)]
    assert max(abs(value - .5) for value in rewards) < 1e-12
    assert abs(expert - .82) < 1e-12
    return {"toy_witness": {"expert": expert, "policy_min": min(rewards), "policy_max": max(rewards), "gap": expert-max(rewards)},
            "faithful_witness": w.verify()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.source / "experiments"))
    import module2_driving as d
    for name, value in (("ordinary_pi_backdoor", original_graph_baseline(d, args.out_dir)),
                        ("calibration", calibration(args.out_dir)),
                        ("theorem_scope", theorem_scope()),
                        ("witness_table", witness_table())):
        (args.out_dir / (name + ".json")).write_text(json.dumps(value, indent=2) + "\n")
        print(name, json.dumps(value), flush=True)
    print("ADDITIONAL_CHECKS_PASS", flush=True)
