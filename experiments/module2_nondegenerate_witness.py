"""Verify the paper's faithful non-degenerate strict-separation witness.

This is the exact finite binary instance in the appendix remark following the
strict-separation proof.  It checks positivity and faithfulness of the natural
and edge-modified observed laws, enumerates all 16 deterministic policies on
``X`` with full context ``(Z1, Z2)``, and verifies exact channel replay.
"""
from __future__ import annotations

import os
import sys
from itertools import product
from typing import Any, Dict


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from ctf_intervention import query_ctf
from diagnostic import (
    graph_ci_signature,
    oracle_ci_signature,
    oracle_from_distribution,
)
from model import CausalDiagram, StructuralCausalModel
from regime_recovery import population_distribution_from_scm
from soft_policy import (
    Policy,
    cpt_from_distribution,
    query_with_policy,
)

from module2_end_to_end import _make_scm


OBSERVED = ("Z1", "Z2", "X", "W")
TRUTH = {("L", "W"): 0}


def build_nondegenerate_witness() -> StructuralCausalModel:
    """Return the appendix SCM with the non-degenerate X and Y mechanisms."""
    graph = CausalDiagram(
        ["Z1", "Z2", "L", "X", "W", "Y"],
        directed_edges=[
            ("Z1", "L"), ("Z1", "X"), ("L", "X"), ("L", "W"),
            ("Z2", "W"), ("Z2", "Y"), ("X", "W"), ("X", "Y"),
            ("W", "Y"),
        ],
        bidirected_edges=[("Z1", "Z2", "U_C")],
    )
    rates = {
        "U_C": 0.50,
        "U_1": 0.10,
        "U_2": 0.20,
        "U_L": 0.25,
        "U_X": 0.15,
        "U_W": 0.10,
        "U_Y": 0.10,
    }
    functions = {
        "Z1": lambda d: d["U_C"] ^ d["U_1"],
        "Z2": lambda d: d["U_C"] ^ d["U_2"],
        "L": lambda d: d["Z1"] ^ d["U_L"],
        "X": lambda d: (d["Z1"] | (1 - d["L"])) ^ d["U_X"],
        "W": lambda d: d["X"] ^ d["L"] ^ d["Z2"] ^ d["U_W"],
        "Y": lambda d: d["W"] ^ (d["X"] & d["Z2"]) ^ d["U_Y"],
    }
    return _make_scm(graph, functions, rates)


def deterministic_policy(actions) -> Policy:
    """Construct a deterministic ``X | (Z1, Z2)`` policy."""
    contexts = tuple(product((0, 1), repeat=2))
    cpt = {
        context: {0: float(action == 0), 1: float(action == 1)}
        for context, action in zip(contexts, actions)
    }
    return Policy("X", ("Z1", "Z2"), cpt)


def verify() -> Dict[str, Any]:
    scm = build_nondegenerate_witness()
    domains = {variable: tuple(scm.D[variable]) for variable in OBSERVED}
    natural = population_distribution_from_scm(scm, OBSERVED)
    regime = population_distribution_from_scm(
        scm,
        OBSERVED,
        ctf_intervention=TRUTH,
    )

    natural_signature = oracle_ci_signature(
        OBSERVED,
        oracle_from_distribution(natural, OBSERVED, domains=domains),
    )
    regime_signature = oracle_ci_signature(
        OBSERVED,
        oracle_from_distribution(regime, OBSERVED, domains=domains),
    )
    natural_faithful = natural_signature == graph_ci_signature(scm.G, OBSERVED)
    regime_faithful = regime_signature == graph_ci_signature(
        scm.G,
        OBSERVED,
        TRUTH,
    )

    rewards = []
    for actions in product((0, 1), repeat=4):
        reward = query_with_policy(
            scm,
            "Y",
            policies=[deterministic_policy(actions)],
        )[(1,)]
        rewards.append(float(reward))

    expert = float(query_ctf(scm, "Y", ctf_intervention=TRUTH)[(1,)])
    replay_cpt = cpt_from_distribution(
        regime,
        OBSERVED,
        "X",
        ("Z1",),
        domains,
    )
    replay = float(
        query_with_policy(
            scm,
            "Y",
            ctf_intervention=TRUTH,
            policies=[Policy("X", ("Z1",), replay_cpt)],
        )[(1,)]
    )

    result = {
        "natural_min_atom": min(natural.values()),
        "regime_min_atom": min(regime.values()),
        "natural_faithful": natural_faithful,
        "regime_faithful": regime_faithful,
        "policy_min": min(rewards),
        "policy_max": max(rewards),
        "distinct_policy_rewards": len({round(value, 12) for value in rewards}),
        "expert": expert,
        "separation_margin": expert - max(rewards),
        "replay": replay,
        "replay_gap": abs(replay - expert),
    }

    assert result["natural_min_atom"] > 0.0
    assert result["regime_min_atom"] > 0.0
    assert result["natural_faithful"]
    assert result["regime_faithful"]
    assert abs(result["policy_min"] - 2385 / 6250) < 1e-12
    assert abs(result["policy_max"] - 3385 / 6250) < 1e-12
    assert result["distinct_policy_rewards"] == 4
    assert abs(result["expert"] - 2283 / 3125) < 1e-12
    assert abs(result["separation_margin"] - 1181 / 6250) < 1e-12
    assert result["replay_gap"] < 1e-12
    return result


def main() -> None:
    result = verify()
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
