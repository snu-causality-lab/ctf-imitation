"""Population end-to-end checks aligned with the revised C1/C2/C3 pipeline.

For the point-recovery rows the estimator receives only
``(G, P^nat(O), P^regime(O))`` plus candidate domains.  The true edge set and
edge values are used only to generate the synthetic regime and to score the
output.

The bow row separately reports (i) the global CI family for C1 and (ii) the
graph-sharp conditional C2 value set given the displayed two-edge regime.
The insufficiency row verifies the faithful C1 switch and reward gap.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Tuple


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model import CausalDiagram, StructuralCausalModel
from ctf_intervention import certify_agent_feasible_regime, query_ctf
from diagnostic import diagnose, oracle_from_distribution
from exact_regime_pipeline import recover_markovian_exact_regime_and_policy
from partial_id_nde import (
    identified_edge_values_nde_bow,
    signature_compatible_edge_values_nde_bow,
)
from regime_recovery import population_distribution_from_scm
from soft_policy import Policy, query_with_policy


Edge = Tuple[str, str]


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


def _make_scm(
    graph: CausalDiagram,
    functions: Mapping[str, Callable],
    rates: Mapping[str, float],
) -> StructuralCausalModel:
    domains = _binary_domains(*(set(graph.V) | set(rates)))
    return StructuralCausalModel(
        graph,
        functions,
        P_U=_bernoulli_product(rates),
        D=domains,
        more_U=set(rates) - graph.U,
        no_cache=True,
    )


def _three_bit_uniform(d: Mapping[str, Any], names: Tuple[str, str, str]) -> int:
    return 4 * d[names[0]] + 2 * d[names[1]] + d[names[2]]


def build_teleop() -> StructuralCausalModel:
    graph = CausalDiagram(
        ["Z", "X", "W", "Y"],
        directed_edges=[
            ("Z", "X"), ("Z", "W"), ("Z", "Y"),
            ("X", "W"), ("X", "Y"), ("W", "Y"),
        ],
    )
    rates = {
        "U_Z": 0.31,
        "U_X": 0.17,
        "U_W0": 0.50,
        "U_W1": 0.50,
        "U_W2": 0.50,
        "U_Y": 0.07,
    }
    w_noise = ("U_W0", "U_W1", "U_W2")
    w_threshold = (1, 3, 5, 7)
    functions = {
        "Z": lambda d: d["U_Z"],
        "X": lambda d: d["Z"] ^ d["U_X"],
        "W": lambda d: int(
            _three_bit_uniform(d, w_noise)
            < w_threshold[2 * d["X"] + d["Z"]]
        ),
        "Y": lambda d: ((d["X"] & d["W"]) | d["Z"]) ^ d["U_Y"],
    }
    return _make_scm(graph, functions, rates)


def build_nde_no_bow() -> StructuralCausalModel:
    graph = CausalDiagram(
        ["X", "W", "T", "S", "Y"],
        directed_edges=[
            ("X", "W"), ("X", "T"), ("W", "T"),
            ("W", "S"), ("T", "Y"), ("S", "Y"),
        ],
    )
    rates = {
        "U_X": 0.37,
        "U_W": 0.13,
        "U_T0": 0.50,
        "U_T1": 0.50,
        "U_T2": 0.50,
        "U_S": 0.19,
        "U_Y": 0.07,
    }
    t_noise = ("U_T0", "U_T1", "U_T2")
    t_threshold = (1, 3, 5, 7)
    functions = {
        "X": lambda d: d["U_X"],
        "W": lambda d: d["X"] ^ d["U_W"],
        "T": lambda d: int(
            _three_bit_uniform(d, t_noise)
            < t_threshold[2 * d["X"] + d["W"]]
        ),
        "S": lambda d: d["W"] ^ d["U_S"],
        "Y": lambda d: (d["T"] | d["S"]) ^ d["U_Y"],
    }
    return _make_scm(graph, functions, rates)


def build_nde_bow() -> StructuralCausalModel:
    graph = CausalDiagram(
        ["X", "W", "T", "S", "Y"],
        directed_edges=[
            ("X", "W"), ("X", "T"), ("W", "T"),
            ("W", "S"), ("T", "Y"), ("S", "Y"),
        ],
        bidirected_edges=[("X", "W", "U_XW")],
    )
    rates = {
        "U_XW": 0.27,
        "U_X": 0.19,
        "U_W0": 0.50,
        "U_W1": 0.50,
        "U_W2": 0.50,
        "U_T0": 0.50,
        "U_T1": 0.50,
        "U_T2": 0.50,
        "U_S": 0.17,
        "U_Y": 0.09,
    }
    w_noise = ("U_W0", "U_W1", "U_W2")
    t_noise = ("U_T0", "U_T1", "U_T2")
    w_thresholds = (1, 4, 2, 3)
    t_thresholds = (1, 3, 5, 7)
    functions = {
        "X": lambda d: d["U_XW"] ^ d["U_X"],
        "W": lambda d: int(
            _three_bit_uniform(d, w_noise)
            < w_thresholds[2 * d["X"] + d["U_XW"]]
        ),
        "T": lambda d: int(
            _three_bit_uniform(d, t_noise)
            < t_thresholds[2 * d["X"] + d["W"]]
        ),
        "S": lambda d: d["W"] ^ d["U_S"],
        "Y": lambda d: (d["T"] | d["S"]) ^ d["U_Y"],
    }
    return _make_scm(graph, functions, rates)


def build_insufficiency() -> StructuralCausalModel:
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
        "U_C": 0.50, "U_1": 0.10, "U_2": 0.20, "U_L": 0.25,
        "U_X": 0.15, "U_W": 0.10, "U_Y": 0.10,
    }
    functions = {
        "Z1": lambda d: d["U_C"] ^ d["U_1"],
        "Z2": lambda d: d["U_C"] ^ d["U_2"],
        "L": lambda d: d["Z1"] ^ d["U_L"],
        "X": lambda d: (d["Z1"] | d["L"]) ^ d["U_X"],
        "W": lambda d: d["X"] ^ d["L"] ^ d["Z2"] ^ d["U_W"],
        "Y": lambda d: d["X"] ^ d["W"] ^ d["Z2"] ^ d["U_Y"],
    }
    return _make_scm(graph, functions, rates)


@dataclass(frozen=True)
class PointCase:
    name: str
    builder: Callable[[], StructuralCausalModel]
    observed: Tuple[str, ...]
    candidates: Tuple[Edge, ...]
    truth: Mapping[Edge, int]
    X: str
    Y: str
    candidate_Z: Tuple[str, ...]


POINT_CASES = (
    PointCase(
        "Tele-op single",
        build_teleop,
        ("Z", "X", "W", "Y"),
        (("X", "W"),),
        {("X", "W"): 1},
        "X", "Y", ("Z",),
    ),
    PointCase(
        "Tele-op multi",
        build_teleop,
        ("Z", "X", "W", "Y"),
        (("X", "W"), ("Z", "W")),
        {("X", "W"): 1, ("Z", "W"): 0},
        "X", "Y", ("Z",),
    ),
    PointCase(
        "NDE no bow",
        build_nde_no_bow,
        ("X", "W", "T", "S", "Y"),
        (("X", "W"), ("X", "T")),
        {("X", "W"): 1, ("X", "T"): 0},
        "X", "Y", (),
    ),
)


def _format_edge_set(edges: Iterable[Edge]) -> str:
    return "{" + ",".join(f"{a}->{b}" for a, b in sorted(edges)) + "}"


def run_point_case(case: PointCase) -> Dict[str, Any]:
    scm = case.builder()
    natural = population_distribution_from_scm(scm, case.observed)
    regime = population_distribution_from_scm(
        scm, case.observed, ctf_intervention=case.truth
    )
    domains = {v: tuple(scm.D[v]) for v in case.observed}

    def imitator_feasible(edges, values) -> bool:
        if (
            edges != frozenset(values)
            or not edges <= frozenset(case.candidates)
        ):
            return False
        try:
            certify_agent_feasible_regime(
                scm.G,
                values,
                observed_variables=case.observed,
                select_available=lambda: True,
                jointly_available=lambda assignment: True,
                joint_support=lambda assignment: True,
                ctf_rand_available=lambda edge: edge in set(case.candidates),
                read_available=lambda variable: variable in set(case.observed),
            )
        except ValueError:
            return False
        return True

    result = recover_markovian_exact_regime_and_policy(
        scm.G,
        case.observed,
        case.candidates,
        natural,
        regime,
        domains,
        case.X,
        case.Y,
        candidate_Z=case.candidate_Z,
        feasible_regime=imitator_feasible,
        expert_feasible_regime=lambda edges, assignment: True,  # independent full-support inputs
        pre_action_readable=case.candidate_Z,
        can_replace_mechanism=True,
    )

    expert_reward = float(
        query_ctf(scm, case.Y, ctf_intervention=case.truth)[(1,)]
    )
    imitator_reward = float("nan")
    if result["status"] == "success":
        imitator_reward = float(
            query_with_policy(
                scm,
                case.Y,
                ctf_intervention=result["value_hat"],
                policies=[result["policy"]],
            )[(1,)]
        )
    return {
        "name": case.name,
        "status": result["status"],
        "truth_edges": _format_edge_set(case.truth),
        "edge_hat": (
            _format_edge_set(result["edge_hat"])
            if result.get("edge_hat") is not None else "not unique"
        ),
        "K_size": len(result["c1"]["compatible_edge_sets"]),
        "A_size": (
            len(result["c2"]["compatible_values"])
            if result.get("c2") is not None else 0
        ),
        "values_correct": result.get("value_hat") == dict(case.truth),
        "Z": (
            "{" + ",".join(sorted(result["Z"])) + "}"
            if result.get("Z") else "{}"
        ),
        "expert_reward": expert_reward,
        "imitator_reward": imitator_reward,
        "reward_gap": abs(expert_reward - imitator_reward),
    }


def run_bow_case() -> Dict[str, Any]:
    scm = build_nde_bow()
    observed = ("X", "W", "T", "S", "Y")
    truth = {("X", "T"): 0, ("X", "W"): 1}
    natural = population_distribution_from_scm(scm, observed)
    regime = population_distribution_from_scm(
        scm, observed, ctf_intervention=truth
    )
    oracle = oracle_from_distribution(
        regime,
        observed,
        {v: tuple(scm.D[v]) for v in observed},
    )
    c1 = diagnose(
        scm.G,
        observed,
        [("X", "T"), ("X", "W"), ("W", "T")],
        oracle,
    )
    c2_rows = identified_edge_values_nde_bow(
        natural,
        regime,
        observed,
        a_T_candidates=(0, 1),
        a_W_candidates=(0, 1),
    )
    compatible = [
        (row["a_T"], row["a_W"])
        for row in c2_rows if row["compatible"]
    ]
    restricted_rows = signature_compatible_edge_values_nde_bow(
        natural,
        regime,
        observed,
        a_T_candidates=(0, 1),
        a_W_candidates=(0, 1),
    )
    restricted_compatible = [
        (row["a_T"], row["a_W"])
        for row in restricted_rows if row["compatible"]
    ]
    return {
        "name": "NDE bow",
        "status": "c1-ambiguous",
        "truth_edges": _format_edge_set(truth),
        "edge_hat": (
            _format_edge_set(c1["E_hat"])
            if c1["E_hat"] is not None else "not unique"
        ),
        "K_size": len(c1["compatible_edge_sets"]),
        "A_size": len(compatible),
        "values_correct": compatible == [(0, 1)],
        "Z": "n/a",
        "expert_reward": float("nan"),
        "imitator_reward": float("nan"),
        "reward_gap": float("nan"),
        "compatible_values": compatible,
        "restricted_compatible_values": restricted_compatible,
        "c2_rows": c2_rows,
    }


def run_insufficiency_case() -> Dict[str, Any]:
    scm = build_insufficiency()
    observed = ("Z1", "Z2", "X", "W")
    truth = {("L", "W"): 1}
    regime = population_distribution_from_scm(
        scm, observed, ctf_intervention=truth
    )
    oracle = oracle_from_distribution(
        regime,
        observed,
        {v: tuple(scm.D[v]) for v in observed},
    )
    c1 = diagnose(scm.G, observed, [("L", "W")], oracle)
    expert = float(query_ctf(scm, "Y", ctf_intervention=truth)[(1,)])
    # The proof gives 1/2 for every ordinary policy. Score one of them
    # here; rebuttal/additional_checks.py independently checks all 16
    # deterministic policies on the two binary pre-action variables.
    constant_policy = Policy("X", (), {(): {0: 1.0, 1: 0.0}})
    ordinary = float(query_with_policy(scm, "Y", policies=[constant_policy])[(1,)])
    return {
        "name": "Strict-separation witness",
        "status": "C1+witness",
        "truth_edges": _format_edge_set(truth),
        "edge_hat": (
            _format_edge_set(c1["E_hat"])
            if c1["E_hat"] is not None else "not unique"
        ),
        "K_size": len(c1["compatible_edge_sets"]),
        "A_size": 0,
        "values_correct": False,
        "Z": "n/a",
        "expert_reward": expert,
        "imitator_reward": ordinary,
        "reward_gap": abs(expert - ordinary),
    }


def _write_csv(rows: Sequence[Mapping[str, Any]], path: str) -> None:
    fields = [
        "name", "status", "truth_edges", "edge_hat", "K_size", "A_size",
        "values_correct", "Z", "expert_reward", "imitator_reward", "reward_gap",
    ]
    with open(path, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        default=os.path.join(HERE, "outputs"),
    )
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rows = [run_point_case(case) for case in POINT_CASES]
    rows.append(run_bow_case())
    rows.append(run_insufficiency_case())
    for row in rows:
        print(
            f"{row['name']:<24} status={row['status']:<14} "
            f"|K|={row['K_size']} |A|={row['A_size']} "
            f"E_hat={row['edge_hat']:<24} gap={row['reward_gap']:.3g}"
        )
        if row["name"] == "NDE bow":
            print(f"  XWT-compatible values={row['compatible_values']}")
            print(
                "  WT restricted-signature values="
                f"{row['restricted_compatible_values']}"
            )

    path = os.path.join(args.out_dir, "module2_end_to_end.csv")
    _write_csv(rows, path)
    print(f"CSV -> {path}")


if __name__ == "__main__":
    main()
