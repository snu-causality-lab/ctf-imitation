"""Exact policy ranges and equal-information response-profile comparisons.

Driving uses independent rational enumeration of the displayed circuit.
The separation variant additionally checks every observed CI with exact
fractions. Bow ablations receive both full laws and the same fixed target;
only natural/regime response-profile sharing changes.
"""
import argparse
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
from ctf_intervention import query_ctf
from diagnostic import all_ci_statements, graph_ci_signature
from module2_driving import build_driving, population_run
from module2_end_to_end import build_insufficiency, build_nde_bow
from partial_id_nde import marginal, conditional_t1_given_xw, bow_joint_feasible_8state
from soft_policy import Policy, query_with_policy


def bernoulli_atoms(rates):
    for bits in product((0, 1), repeat=len(rates)):
        mass = F(1)
        for b, rate in zip(bits, rates):
            mass *= rate if b else 1 - rate
        yield bits, mass


def driving_exact():
    roots = tuple(bernoulli_atoms(list(map(F, (".40", ".29", ".21", ".15")))))
    noises = tuple(bernoulli_atoms(list(map(F, (".37", ".12", ".08", ".10", ".08")))))
    def maj(a, b, c):
        return int(a + b + c >= 2)
    def reward(context, intervention=None, edge=None):
        r, t, v, p = context
        result = F(0)
        for (u, ex, ew, em, ey), mass in noises:
            x = maj(r, t, v) ^ ex if intervention is None else intervention
            w = maj(x if edge is None else edge, r ^ p, u) ^ ew
            m = w ^ t ^ em
            y = maj(m, u, (1 - x) & p) ^ ey
            result += mass * y
        return result
    q = {z: [reward(z, x) for x in (0, 1)] for z, _ in roots}
    low = sum(p * min(q[z]) for z, p in roots)
    high = sum(p * max(q[z]) for z, p in roots)
    expert = sum(p * reward(z, edge=1) for z, p in roots)
    do0 = sum(p * q[z][0] for z, p in roots)
    do1 = sum(p * q[z][1] for z, p in roots)
    weight = (expert - do1) / (high - do1)
    assert low == F(".20363275904") and high == F(".35536901504")
    assert expert == F(".319215231014144")
    assert 0 < weight < 1 and weight * high + (1 - weight) * do1 == expert
    maximizer = {z: int(q[z][1] > q[z][0]) for z, _ in roots}
    assert all(x == int(z[0] == z[1] == z[3] == 0) for z, x in maximizer.items())
    scm = build_driving()
    check = population_run(scm, full_signature=False)
    assert abs(check["expert"] - float(expert)) < 1e-12
    for key, exact in (("do0", do0), ("do1", do1)):
        assert abs(check[key] - float(exact)) < 1e-12
    mixed = Policy("X", ("R", "T", "V", "P"), {
        z: {1: float(weight * x + 1 - weight), 0: float(weight * (1 - x))}
        for z, x in maximizer.items()})
    scored = query_with_policy(scm, "Y", policies=[mixed])[(1,)]
    assert abs(scored - float(expert)) < 1e-12
    return {"minimum": str(low), "maximum": str(high), "expert": str(expert),
            "do0": str(do0), "do1": str(do1), "mix_weight": str(weight),
            "range_decimal": [float(low), float(high)], "mixture_crosscheck": scored}


def exact_marginal(joint, order, targets):
    indices = [order.index(v) for v in targets]
    out = defaultdict(F)
    for row, mass in joint.items():
        out[tuple(row[i] for i in indices)] += mass
    return out


def exact_ci(joint, order, c, d, s):
    s = tuple(sorted(s))
    cds = exact_marginal(joint, order, (c, d) + s)
    cs = exact_marginal(joint, order, (c,) + s)
    ds = exact_marginal(joint, order, (d,) + s)
    ps = exact_marginal(joint, order, s)
    return all(p * ps[row[2:]] == cs[(row[0],) + row[2:]] * ds[(row[1],) + row[2:]]
               for row, p in cds.items())


def separation_exact():
    order = ("Z1", "Z2", "X", "W")
    atoms = tuple(bernoulli_atoms(list(map(F, (".50", ".10", ".20", ".25", ".15", ".10", ".10")))))
    def evaluate(edge=False, policy=None):
        law = defaultdict(F)
        reward = F(0)
        for (uc, u1, u2, ul, ux, uw, uy), mass in atoms:
            z1, z2 = uc ^ u1, uc ^ u2
            latent = z1 ^ ul
            natural_x = (z1 | (1 - latent)) ^ ux
            actions = {natural_x: F(1)} if policy is None else policy(z1, z2)
            for x, px in actions.items():
                w = x ^ (0 if edge else latent) ^ z2 ^ uw
                y = w ^ (x & z2) ^ uy
                law[(z1, z2, x, w)] += mass * px
                reward += mass * px * y
        return law, reward
    natural, _ = evaluate()
    regime, expert = evaluate(edge=True)
    graph = build_insufficiency().G
    for law, edges in ((natural, ()), (regime, (("L", "W"),))):
        assert len(law) == 16 and min(law.values()) > 0
        ci = frozenset((c, d, s) for c, d, s in all_ci_statements(order)
                       if exact_ci(law, order, c, d, s))
        assert ci == graph_ci_signature(graph, order, edges)
    rewards = []
    for bits in product((0, 1), repeat=4):
        rewards.append(evaluate(policy=lambda a, b: {bits[2 * a + b]: F(1)})[1])
    xz = exact_marginal(regime, order, ("Z1", "X"))
    z = exact_marginal(regime, order, ("Z1",))
    replay = evaluate(edge=True, policy=lambda a, b: {x: xz[(a, x)] / z[(a,)] for x in (0, 1)})[1]
    assert (min(rewards), max(rewards), expert) == (F(".3816"), F(".5416"), F(".73056"))
    assert replay == expert and len(set(rewards)) == 4
    return {"minimum": str(min(rewards)), "maximum": str(max(rewards)),
            "expert": str(expert), "gap": str(expert - max(rewards)),
            "exact_observed_faithfulness": True, "exact_replay": True}


def bow_equal_information():
    scm = build_nde_bow()
    order = ("X", "W", "T", "S", "Y")
    natural = dict(query_ctf(scm, order))
    regime = dict(query_ctf(scm, order, ctf_intervention={("X", "T"): 0, ("X", "W"): 1}))
    nxw, rxw = [marginal(p, order, ("X", "W")) for p in (natural, regime)]
    nt = conditional_t1_given_xw(natural, order)
    rt = conditional_t1_given_xw(regime, order)
    # Unmodified singleton mechanisms must agree in both full laws.
    kernels = {}
    for child, parents in (("S", ("W",)), ("Y", ("T", "S"))):
        rows = []
        for law in (natural, regime):
            joint = marginal(law, order, parents + (child,))
            pa = marginal(law, order, parents)
            rows.append({key: val / pa[key[:-1]] for key, val in joint.items()})
        assert max(abs(rows[0][k] - rows[1][k]) for k in rows[0]) < 1e-12
        kernels[child] = rows[0]
    # Reconstruct all 32 cells, so neither ablation drops observed data.
    for law, xw, tkernel in ((natural, nxw, nt), (regime, rxw, rt)):
        for (x, w, t, s, y), mass in law.items():
            pred = xw[(x, w)] * (tkernel[(x, w)] if t else 1 - tkernel[(x, w)])
            pred *= kernels["S"][(w, s)] * kernels["Y"][(t, s, y)]
            assert abs(pred - mass) < 1e-12
    assert all(abs(rt[(0, w)] - rt[(1, w)]) < 1e-12 for w in (0, 1))
    states = np.array(list(product((0, 1), repeat=3)))
    def bow_block(law, a=None):
        A, b = [], []
        for x, w in product((0, 1), repeat=2):
            A.append(((states[:, 0] == x) & (states[:, 1 + (x if a is None else a)] == w)).astype(float))
            b.append(law[(x, w)])
        return A, b
    def feasible(A, b):
        return linprog(np.zeros(8), A_eq=A, b_eq=b, bounds=(0, None), method="highs").success
    output = {"separate_both": [], "share_T_only": [], "share_both": []}
    for aT, aW in product((0, 1), repeat=2):
        A, b = bow_block(nxw)
        B, c = bow_block(rxw, aW)
        assert feasible(A, b) and feasible(B, c)
        output["separate_both"].append([aT, aW])
        share_t = all(abs(nt[(aT, w)] - rt[(x, w)]) < 1e-12 for x, w in product((0, 1), repeat=2))
        if share_t:
            output["share_T_only"].append([aT, aW])
            if feasible(A + B, b + c):
                assert bow_joint_feasible_8state(nxw, rxw, aW)
                output["share_both"].append([aT, aW])
    assert output == {"separate_both": [[0, 0], [0, 1], [1, 0], [1, 1]],
                      "share_T_only": [[0, 0], [0, 1]], "share_both": [[0, 1]]}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(ROOT / "experiments" / "outputs"))
    args = parser.parse_args()
    result = {"driving": driving_exact(), "separation_variant": separation_exact(),
              "bow_equal_information": bow_equal_information()}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "module2_policy_scope.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
