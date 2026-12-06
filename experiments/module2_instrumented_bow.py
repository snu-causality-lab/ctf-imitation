"""Instrumented bow: full pipeline on the reported instance plus the sweep.

Graph: Z -> X, X -> W, X <-> W (bow confounder U), X -> T, W -> T; all
variables binary and observed; c-components {Z}, {X, W}, {T}.  Reported
instance (appendix "Instrumented bow details"):

    X = Z ^ U ^ e_X,   W = X ^ U ^ e_W,   T = (X | W) ^ e_T,

with P(Z=1) = .6, P(U=1) = .4, and noise rates .15/.1/.1; the true
regime is E* = {X->W} with a = 1, giving expert reward
P^regime(T=1) = .7152.

C1 compares the complete singleton-pair CI basis of every candidate
subset of {X->W, X->T} against I(P^regime); only {X->W} matches.
C2 instantiates the joint natural-regime response-type program on the
{X, W} component: profiles r = (r_X : D(Z) -> D(X), r_W : D(X) -> D(W))
(sixteen), and one phi must reproduce both laws; the LP is feasible for
a = 1 and infeasible for a = 0, while the unmodified {T} component
satisfies P^regime(t | x, w) = P^nat(t | x, w) exactly.  C3 searches
Z' in {Z, W}: the empty set and {Z} fail through X <-> W -> T, {W}
passes, and pi(x | w) = P^regime(x | w) reproduces the expert reward to
machine precision.

The sweep enumerates 96 mechanism variants (4 x 4 x 3 mechanism menus
-- gates {XOR, OR, AND, NOR} for X and W, {OR, XOR, AND} for T -- with
both injected values) and counts the instances passing positivity,
double faithfulness, singleton C1, singleton C2, and machine-precision
C3: 27 of 96 pass.

Usage:
    python experiments/module2_instrumented_bow.py            # instance
    python experiments/module2_instrumented_bow.py --sweep
"""
from __future__ import annotations

import argparse
import os
import sys
from itertools import product
from typing import Any, Callable, Dict, Mapping, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model import CausalDiagram, StructuralCausalModel
from ctf_intervention import query_ctf, regime_pi_backdoor_admissible
from diagnostic import all_ci_statements, graph_ci_signature
from soft_policy import Policy, query_with_policy


ORDER: Tuple[str, ...] = ("Z", "X", "W", "T")
EDGE = ("X", "W")
CANDIDATES = (("X", "W"), ("X", "T"))
EXPECTED_EXPERT = 0.7152

# mechanism menus for the sweep (4 x 4 x 3); the reported instance is
# (xor, xor, or)
X_MENU: Dict[str, Callable[[int, int], int]] = {
    "xor": lambda z, u: z ^ u,
    "or": lambda z, u: z | u,
    "and": lambda z, u: z & u,
    "nor": lambda z, u: 1 - (z | u),
}
W_MENU: Dict[str, Callable[[int, int], int]] = {
    "xor": lambda x, u: x ^ u,
    "or": lambda x, u: x | u,
    "and": lambda x, u: x & u,
    "nor": lambda x, u: 1 - (x | u),
}
T_MENU: Dict[str, Callable[[int, int], int]] = {
    "or": lambda x, w: x | w,
    "xor": lambda x, w: x ^ w,
    "and": lambda x, w: x & w,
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


def build_bow(x_mech: str = "xor", w_mech: str = "xor",
              t_mech: str = "or") -> StructuralCausalModel:
    graph = CausalDiagram(
        list(ORDER),
        directed_edges=[("Z", "X"), ("X", "W"), ("X", "T"), ("W", "T")],
        bidirected_edges=[("X", "W", "U")],
    )
    rates = {"U_Z": 0.6, "U": 0.4, "U_X": 0.15, "U_W": 0.10, "U_T": 0.10}
    fx, fw, ft = X_MENU[x_mech], W_MENU[w_mech], T_MENU[t_mech]
    functions = {
        "Z": lambda d: d["U_Z"],
        "X": lambda d: fx(d["Z"], d["U"]) ^ d["U_X"],
        "W": lambda d: fw(d["X"], d["U"]) ^ d["U_W"],
        "T": lambda d: ft(d["X"], d["W"]) ^ d["U_T"],
    }
    domains = _binary_domains(*(set(graph.V) | set(rates)))
    return StructuralCausalModel(
        graph, functions,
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


def ci_holds(arr: np.ndarray, names: Tuple[str, str],
             cond: Sequence[str], tol: float = 1e-9) -> bool:
    idx = {name: k for k, name in enumerate(ORDER)}
    axes = [idx[c] for c in cond] + [idx[names[0]], idx[names[1]]]
    drop = tuple(i for i in range(arr.ndim) if i not in axes)
    sub = arr.sum(axis=drop)
    order = sorted(axes)
    sub = np.transpose(sub, [order.index(a) for a in axes]).reshape(-1, 2, 2)
    for stratum in sub:
        total = stratum.sum()
        if total <= tol:
            continue
        outer = np.outer(stratum.sum(axis=1), stratum.sum(axis=0)) / total
        if np.abs(stratum - outer).max() > tol:
            return False
    return True


def distribution_ci_signature(arr: np.ndarray) -> frozenset:
    return frozenset(
        (C, D, S) for C, D, S in all_ci_statements(ORDER)
        if ci_holds(arr, (C, D), tuple(sorted(S)))
    )


def c1_matches(scm: StructuralCausalModel, reg_arr: np.ndarray):
    observed = distribution_ci_signature(reg_arr)
    matches = []
    for k in range(len(CANDIDATES) + 1):
        from itertools import combinations
        for subset in combinations(CANDIDATES, k):
            if graph_ci_signature(scm.G, ORDER, E_star=subset) == observed:
                matches.append(subset)
    return matches


# --- C2: joint natural-regime response-type LP --------------------------------

def response_profiles():
    """All (r_X, r_W) with r_X : D(Z) -> D(X) and r_W : D(X) -> D(W)."""
    maps = list(product((0, 1), repeat=2))       # value at input 0, input 1
    return list(product(maps, maps))             # 16 profiles


def joint_lp_feasible(nat_arr: np.ndarray, reg_arr: np.ndarray,
                      a: int, tol: float = 1e-9) -> bool:
    """One shared phi over the 16 profiles must reproduce both laws."""
    profiles = response_profiles()
    idx = {name: k for k, name in enumerate(ORDER)}
    nat_zxw = nat_arr.sum(axis=idx["T"])         # (Z, X, W)
    reg_zxw = reg_arr.sum(axis=idx["T"])
    pz = nat_zxw.sum(axis=(1, 2))

    rows, rhs = [], []
    for z in (0, 1):
        for x, w in product((0, 1), repeat=2):
            rows.append([1.0 if (rx[z] == x and rw[x] == w) else 0.0
                         for rx, rw in profiles])
            rhs.append(nat_zxw[z, x, w] / pz[z])
            rows.append([1.0 if (rx[z] == x and rw[a] == w) else 0.0
                         for rx, rw in profiles])
            rhs.append(reg_zxw[z, x, w] / pz[z])
    rows.append([1.0] * len(profiles))
    rhs.append(1.0)

    # feasibility via minimum L1 slack
    n = len(profiles)
    m = len(rows)
    A = np.asarray(rows)
    A_eq = np.hstack([A, np.eye(m), -np.eye(m)])
    c = np.concatenate([np.zeros(n), np.ones(2 * m)])
    res = linprog(c, A_eq=A_eq, b_eq=np.asarray(rhs),
                  bounds=[(0, None)] * (n + 2 * m), method="highs")
    return res.status == 0 and res.fun < tol


# --- pipeline on one instance -------------------------------------------------

def cpt_from_joint(arr: np.ndarray, target: str,
                   context: Sequence[str]) -> Policy:
    idx = {name: k for k, name in enumerate(ORDER)}
    axes = [idx[c] for c in context] + [idx[target]]
    drop = tuple(i for i in range(arr.ndim) if i not in axes)
    sub = arr.sum(axis=drop)
    order = sorted(axes)
    sub = np.transpose(sub, [order.index(a) for a in axes])
    cpt: Dict[Tuple[Any, ...], Dict[Any, float]] = {}
    for values in product((0, 1), repeat=len(context)):
        row = sub[values]
        total = row.sum()
        cpt[values] = ({0: 0.5, 1: 0.5} if total <= 0
                       else {0: row[0] / total, 1: row[1] / total})
    return Policy(target, tuple(context), cpt)


def run_instance(scm: StructuralCausalModel, a_true: int,
                 strict: bool = True) -> Dict[str, Any]:
    p_nat = query_ctf(scm, ORDER)
    p_reg = query_ctf(scm, ORDER, ctf_intervention={EDGE: a_true})
    nat_arr, reg_arr = joint_array(p_nat), joint_array(p_reg)

    out: Dict[str, Any] = {}
    out["positivity"] = bool(nat_arr.min() > 0 and reg_arr.min() > 0)
    out["faithful_nat"] = (graph_ci_signature(scm.G, ORDER)
                           == distribution_ci_signature(nat_arr))
    out["faithful_reg"] = (graph_ci_signature(scm.G, ORDER, E_star=[EDGE])
                           == distribution_ci_signature(reg_arr))

    matches = c1_matches(scm, reg_arr)
    out["c1_singleton"] = matches == [(EDGE,)]

    feas = {a: joint_lp_feasible(nat_arr, reg_arr, a) for a in (0, 1)}
    out["c2_feasible"] = feas
    out["c2_singleton"] = feas[a_true] and not feas[1 - a_true]
    compatible_values = [a for a, feasible in feas.items() if feasible]
    a_hat = compatible_values[0] if len(compatible_values) == 1 else None
    out["a_hat"] = a_hat

    idx = {name: k for k, name in enumerate(ORDER)}
    t_nat = nat_arr.sum(axis=idx["Z"])
    t_reg = reg_arr.sum(axis=idx["Z"])
    cond_nat = t_nat / t_nat.sum(axis=-1, keepdims=True)
    cond_reg = t_reg / t_reg.sum(axis=-1, keepdims=True)
    out["t_invariant"] = bool(np.abs(cond_nat - cond_reg).max() < 1e-9)

    expert = reg_arr[..., 1].sum() if ORDER[-1] == "T" else None
    out["expert"] = float(sum(
        mass for assignment, mass in p_reg.items()
        if int(assignment[ORDER.index("T")]) == 1))

    if matches == [(EDGE,)] and a_hat is not None:
        pol = cpt_from_joint(reg_arr, "X", ("W",))
        deployed = query_with_policy(
            scm,
            ("T",),
            ctf_intervention={matches[0][0]: a_hat},
            policies=[pol],
        )[(1,)]
        out["c3_gap"] = abs(deployed - out["expert"])
        out["c3_ok"] = out["c3_gap"] < 1e-12
    else:
        out["c3_gap"] = float("inf")
        out["c3_ok"] = False
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()

    scm = build_bow()
    result = run_instance(scm, a_true=1)
    print("reported instance (X=Z^U, W=X^U, T=(X|W); a=1)")
    print(f"  expert P^regime(T=1)      {result['expert']:.4f}"
          f"  (paper .7152)")
    print(f"  C1 singleton {{X->W}}      {result['c1_singleton']}")
    print(f"  C2 LP feasible a=1/a=0    "
          f"{result['c2_feasible'][1]}/{result['c2_feasible'][0]}")
    print(f"  T-component invariant     {result['t_invariant']}")
    print(f"  C3 gap                    {result['c3_gap']:.2e}")

    assert abs(result["expert"] - EXPECTED_EXPERT) < 5e-5
    assert result["c1_singleton"]
    assert result["c2_feasible"][1] and not result["c2_feasible"][0]
    assert result["t_invariant"]
    assert result["c3_ok"]
    # C3 admissibility pattern: {} and {Z} fail, {W} passes
    assert not regime_pi_backdoor_admissible(scm.G, [EDGE], "X", "T", set())
    assert not regime_pi_backdoor_admissible(scm.G, [EDGE], "X", "T", {"Z"})
    assert regime_pi_backdoor_admissible(scm.G, [EDGE], "X", "T", {"W"})
    print("reported instance: all assertions pass")

    if args.sweep:
        passing = 0
        for x_mech, w_mech, t_mech in product(X_MENU, W_MENU, T_MENU):
            for a in (0, 1):
                variant = build_bow(x_mech, w_mech, t_mech)
                r = run_instance(variant, a_true=a)
                ok = (r["positivity"] and r["faithful_nat"]
                      and r["faithful_reg"] and r["c1_singleton"]
                      and r["c2_singleton"] and r["c3_ok"])
                if ok:
                    passing += 1
        total = len(X_MENU) * len(W_MENU) * len(T_MENU) * 2
        print(f"\nsweep: {passing} of {total} mechanism variants pass "
              "positivity, double faithfulness, singleton C1, singleton C2, "
              "and machine-precision C3")


if __name__ == "__main__":
    main()
