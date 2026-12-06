"""Channel-less baselines on the population benchmark tasks.

Implements the appendix "Baseline protocol": both baselines receive the
expert-regime population law and deploy in the natural system without
the counterfactual channel.

  * Behavior cloning uses the context of all observed non-descendants of
    X (evaluated before X): pi_BC(x | ctx) = P^regime(x | ctx).
  * Blind Zhang searches the same pool for a pi-backdoor set in the
    NATURAL graph and abstains when none exists (the witness row).

In the point rows every modified child is strictly downstream of X and
of the contexts, so both policies deploy the natural behavior
conditional on their contexts, and their rewards equal P^nat(Y) exactly
-- for two different reasons: where X is unconfounded given the context
the mechanism replacement is distributionally inert; in the witness row
the reward is policy-invariant.  The script asserts both facts.

Rewards are analytic population values throughout; nothing is estimated.

Usage:
    python experiments/module2_baselines.py
"""
from __future__ import annotations

import os
import sys
from itertools import product
from typing import Any, Dict, Mapping, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

from ctf_intervention import query_ctf
from soft_policy import Policy, find_regime_pi_backdoor, query_with_policy

from module2_end_to_end import POINT_CASES, build_insufficiency


def marginal_reward(dist: Mapping[Tuple[Any, ...], float],
                    order: Sequence[str], y: str) -> float:
    y_index = list(order).index(y)
    return sum(mass for assignment, mass in dist.items()
               if int(assignment[y_index]) == 1)


def cpt_from_dist(dist: Mapping[Tuple[Any, ...], float],
                  order: Sequence[str], target: str,
                  context: Sequence[str]) -> Policy:
    order = list(order)
    t = order.index(target)
    ctx = [order.index(c) for c in context]
    cpt: Dict[Tuple[Any, ...], Dict[Any, float]] = {}
    for values in product((0, 1), repeat=len(ctx)):
        num = {0: 0.0, 1: 0.0}
        for assignment, mass in dist.items():
            if all(int(assignment[c]) == v for c, v in zip(ctx, values)):
                num[int(assignment[t])] += mass
        total = num[0] + num[1]
        cpt[values] = ({0: 0.5, 1: 0.5} if total <= 0
                       else {0: num[0] / total, 1: num[1] / total})
    return Policy(target, tuple(context), cpt)


def main() -> None:
    print(f"{'task':22s} {'P^nat(Y)':>9s} {'expert':>8s} "
          f"{'BC':>8s} {'Zhang':>10s}")
    for case in POINT_CASES:
        scm = case.builder()
        order = case.observed
        p_nat = query_ctf(scm, order)
        p_reg = query_ctf(scm, order, ctf_intervention=dict(case.truth))
        nat_reward = marginal_reward(p_nat, order, case.Y)
        expert = marginal_reward(p_reg, order, case.Y)

        # context pool: observed non-descendants of X in the NATURAL graph
        pool = tuple(sorted(
            (set(order) - {case.X, case.Y}) - scm.G.de(case.X)))

        # behavior cloning
        bc = cpt_from_dist(p_reg, order, case.X, pool)
        bc_reward = query_with_policy(scm, (case.Y,), policies=[bc])[(1,)]
        assert abs(bc_reward - nat_reward) < 1e-12, \
            f"{case.name}: BC reward {bc_reward} != P^nat(Y) {nat_reward}"

        # blind Zhang: pi-backdoor in the natural graph (E* = empty)
        z_set = find_regime_pi_backdoor(
            scm.G, [], case.X, case.Y,
            candidate_Z=pool, observed=order)
        if z_set is None:
            zhang = "abstain"
        else:
            pol = cpt_from_dist(p_reg, order, case.X, tuple(sorted(z_set)))
            z_reward = query_with_policy(scm, (case.Y,), policies=[pol])[(1,)]
            assert abs(z_reward - nat_reward) < 1e-12, \
                f"{case.name}: Zhang reward {z_reward} != P^nat(Y) {nat_reward}"
            zhang = f"{z_reward:.4f}"

        print(f"{case.name:22s} {nat_reward:9.4f} {expert:8.4f} "
              f"{bc_reward:8.4f} {zhang:>10s}")

    # --- strict-separation witness row ---------------------------------
    scm = build_insufficiency()
    order = ("Z1", "Z2", "X", "W", "Y")
    truth = {("L", "W"): 1}
    p_nat = query_ctf(scm, order)
    p_reg = query_ctf(scm, order, ctf_intervention=truth)
    nat_reward = marginal_reward(p_nat, order, "Y")
    expert = marginal_reward(p_reg, order, "Y")
    pool = ("Z1", "Z2")
    bc = cpt_from_dist(p_reg, order, "X", pool)
    bc_reward = query_with_policy(scm, ("Y",), policies=[bc])[(1,)]
    assert abs(bc_reward - nat_reward) < 1e-12
    assert abs(bc_reward - 0.5) < 1e-12, "witness reward is policy-invariant at 1/2"
    z_set = find_regime_pi_backdoor(scm.G, [], "X", "Y",
                                    candidate_Z=pool, observed=order)
    assert z_set is None, "blind Zhang must abstain on the witness"
    print(f"{'Strict-separation witness':22s} {nat_reward:9.4f} {expert:8.4f} "
          f"{bc_reward:8.4f} {'abstain':>10s}")

    print("\nall baseline rewards equal P^nat(Y); blind Zhang abstains on "
          "the witness row")


if __name__ == "__main__":
    main()
