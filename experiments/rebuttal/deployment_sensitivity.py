"""Exact deployment sensitivity in the published binary driving SCM."""
import argparse
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

EXPERIMENTS = Path(__file__).resolve().parents[1]
# A rerun writes here; the stored records stay as the reference to compare with.
DEFAULT_OUTPUT = EXPERIMENTS / "outputs" / "deployment_sensitivity.csv"
REFERENCE = EXPERIMENTS.parent / "rebuttal_results" / "deployment_sensitivity.csv"
sys.path.insert(0, str(EXPERIMENTS))

from module2_driving import (
    EDGE, INJECTED, ORDER, StructuralCausalModel, build_driving,
    cpt_from_array, joint_array, query_ctf, query_with_policy,
)

F = Fraction
GRIP = F("0.37")
FAILURE_RATES = tuple(map(F, ("0", ".05", ".10", ".20")))
SHIFTED_RATES = tuple(map(F, (".37", ".42", ".47", ".57")))


def shifted_scm(base, grip):
    """Reweight only the common grip bit without altering the structural functions."""
    old, new = float(GRIP), float(grip)

    def shifted_mass(noise):
        ratio = new / old if noise["U_WY"] else (1 - new) / (1 - old)
        return base.P_U(noise) * ratio

    return StructuralCausalModel(base.G, base.F, shifted_mass, base.D,
                                 base.more_U, no_cache=True)


def engine_rewards(base, policy, grip):
    scm = shifted_scm(base, grip)
    override = {EDGE: INJECTED}
    expert = query_ctf(scm, "Y", ctf_intervention=override)[(1,)]
    success = query_with_policy(scm, "Y", ctf_intervention=override, policies=[policy])[(1,)]
    failure = query_with_policy(scm, "Y", policies=[policy])[(1,)]
    return expert, success, failure


def majority(a, b, c):
    return int(a + b + c >= 2)


def exact_rewards(grip):
    """Separate rational calculation with the benchmark equations and nine exogenous bits."""
    rates = (F(".40"), F(".29"), F(".21"), F(".15"), grip,
             F(".12"), F(".08"), F(".10"), F(".08"))
    expert = success = failure = F(0)
    for bits in product((0, 1), repeat=len(rates)):
        r, t, v, p, u, ex, ew, em, ey = bits
        mass = F(1)
        for bit, rate in zip(bits, rates):
            mass *= rate if bit else 1 - rate

        def reward(action, installed):
            w = majority(1 if installed else action, r ^ p, u) ^ ew
            m = w ^ t ^ em
            return majority(m, u, (1 - action) & p) ^ ey

        expert += mass * reward(majority(r, t, v) ^ ex, installed=True)
        # P_demo(X=1 | R,T) from the original independent V and X noise.
        # This policy is integrated with fresh randomness, separately from natural X.
        planner_on = sum((rate for vis, rate in ((0, 1-rates[2]), (1, rates[2]))
                          if majority(r, t, vis)), F(0))
        p_one = rates[5] + (1 - 2 * rates[5]) * planner_on
        for x, px in ((0, 1-p_one), (1, p_one)):
            success += mass * px * reward(x, installed=True)
            failure += mass * px * reward(x, installed=False)
    return expert, success, failure


def evaluate():
    base = build_driving()
    demo_joint = query_ctf(base, ORDER, ctf_intervention={EDGE: INJECTED})
    frozen = cpt_from_array(joint_array(demo_joint), "X", ("R", "T"))
    totals = {}
    for grip in SHIFTED_RATES:
        totals[grip] = exact_rewards(grip)
        reference = engine_rewards(base, frozen, grip)
        if any(abs(float(exact) - empirical) > 1e-12
               for exact, empirical in zip(totals[grip], reference)):
            raise ValueError(f"Independent evaluators disagree at grip prevalence {grip}")
    original = totals[GRIP][0]
    if original != F(".319215231014144") or totals[GRIP][1] != original:
        raise ValueError("Zero-perturbation control does not reproduce published replay")
    points = ([("execution_failure", rate, GRIP) for rate in FAILURE_RATES]
              + [("grip_prevalence", F(0), grip) for grip in SHIFTED_RATES])
    rows = []
    for condition, failure_rate, grip in points:
        expert, success, failure = totals[grip]
        deployed = (1-failure_rate) * success + failure_rate * failure
        rows.append({
            "condition": condition, "failure_probability": float(failure_rate),
            "grip_prevalence": float(grip), "demo_expert_reward": float(original),
            "deployment_expert_reward": float(expert), "deployed_reward": float(deployed),
            "abs_gap_to_demo": float(abs(deployed-original)),
            "abs_gap_to_deployment_expert": float(abs(deployed-expert)),
        })
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help="CSV to write (default: %(default)s); compare it with the "
             "stored rebuttal_results/deployment_sensitivity.csv",
    )
    target = parser.parse_args().output
    result = evaluate()
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=result[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
