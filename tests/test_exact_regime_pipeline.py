import os
import sys
import unittest


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model import CausalDiagram, StructuralCausalModel
from ctf_intervention import certify_agent_feasible_regime, query_ctf
from exact_regime_pipeline import recover_markovian_exact_regime_and_policy
from regime_recovery import population_distribution_from_scm
from soft_policy import query_with_policy


def bernoulli_product(rates):
    def probability(assignment):
        mass = 1.0
        for variable, rate in rates.items():
            value = assignment[variable]
            mass *= rate if value else 1.0 - rate
        return mass
    return probability


class ExactRegimePipelineTests(unittest.TestCase):
    def test_pipeline_rejects_regime_edges_into_policy_mechanism(self):
        graph = CausalDiagram(
            ["A", "X", "Y"],
            directed_edges=[("A", "X"), ("X", "Y")],
        )
        with self.assertRaisesRegex(ValueError, "edges into X"):
            recover_markovian_exact_regime_and_policy(
                graph,
                ("A", "X", "Y"),
                [("A", "X")],
                {},
                {},
                {v: (0, 1) for v in graph.V},
                X="X",
                Y="Y",
            )

    def test_agent_feasibility_requires_sampling_operations_and_accepts_extra_certificate(self):
        graph = CausalDiagram(
            ["X", "W", "Y"],
            directed_edges=[("X", "W"), ("W", "Y")],
        )
        regime = {("X", "W"): 1}
        certified = certify_agent_feasible_regime(
            graph,
            regime,
            observed_variables=("X", "W", "Y"),
            select_available=lambda: True,
            jointly_available=lambda assignment: True,
            joint_support=lambda assignment: True,
            ctf_rand_available=lambda edge: edge == ("X", "W"),
            read_available=lambda variable: variable in {"X", "W", "Y"},
        )
        self.assertEqual(certified, regime)
        with self.assertRaises(ValueError):
            certify_agent_feasible_regime(
                graph,
                regime,
                observed_variables=("X", "W", "Y"),
                select_available=lambda: False,
                jointly_available=lambda assignment: True,
                joint_support=lambda assignment: True,
                ctf_rand_available=lambda edge: True,
                read_available=lambda variable: True,
            )
        with self.assertRaises(ValueError):
            certify_agent_feasible_regime(
                graph,
                regime,
                observed_variables=("X", "W", "Y"),
                select_available=lambda: True,
                jointly_available=lambda assignment: True,
                joint_support=lambda assignment: True,
                ctf_rand_available=lambda edge: False,
                read_available=lambda variable: True,
            )
        with self.assertRaises(ValueError):
            certify_agent_feasible_regime(
                graph,
                regime,
                observed_variables=("X", "W", "Y"),
                select_available=lambda: True,
                jointly_available=lambda assignment: True,
                joint_support=lambda assignment: True,
                ctf_rand_available=lambda edge: True,
                read_available=lambda variable: variable != "Y",
            )
        certified_with_extra_constraint = certify_agent_feasible_regime(
            graph,
            regime,
            observed_variables=("X", "W", "Y"),
            select_available=lambda: True,
            jointly_available=lambda assignment: True,
            joint_support=lambda assignment: True,
            ctf_rand_available=lambda edge: True,
            read_available=lambda variable: True,
            conflict_free=lambda assignment: True,
        )
        self.assertEqual(certified_with_extra_constraint, regime)
        with self.assertRaises(ValueError):
            certify_agent_feasible_regime(
                graph,
                regime,
                observed_variables=("X", "W", "Y"),
                select_available=lambda: True,
                jointly_available=lambda assignment: True,
                joint_support=lambda assignment: True,
                ctf_rand_available=lambda edge: True,
                read_available=lambda variable: True,
                conflict_free=lambda assignment: False,
            )

    def test_single_edge_data_only_pipeline_matches_reward(self):
        graph = CausalDiagram(
            ["X", "W", "Y"],
            directed_edges=[("X", "W"), ("X", "Y"), ("W", "Y")],
        )
        rates = {"U_X": 0.35, "U_W": 0.10, "U_Y": 0.12}
        domains = {v: (0, 1) for v in graph.V | set(rates)}
        scm = StructuralCausalModel(
            graph,
            {
                "X": lambda d: d["U_X"],
                "W": lambda d: d["X"] ^ d["U_W"],
                "Y": lambda d: (d["X"] | d["W"]) ^ d["U_Y"],
            },
            P_U=bernoulli_product(rates),
            D=domains,
            more_U=set(rates),
            no_cache=True,
        )
        observed = ("X", "W", "Y")
        truth = {("X", "W"): 1}
        natural = population_distribution_from_scm(scm, observed)
        regime = population_distribution_from_scm(
            scm, observed, ctf_intervention=truth
        )

        unchecked = recover_markovian_exact_regime_and_policy(
            graph,
            observed,
            [("X", "W"), ("X", "Y")],
            natural,
            regime,
            {v: domains[v] for v in observed},
            X="X",
            Y="Y",
        )
        self.assertEqual(
            unchecked["status"],
            "imitator_feasibility_unchecked",
        )
        self.assertIsNone(unchecked["policy"])

        result = recover_markovian_exact_regime_and_policy(
            graph,
            observed,
            [("X", "W"), ("X", "Y")],
            natural,
            regime,
            {v: domains[v] for v in observed},
            X="X",
            Y="Y",
            pre_action_readable=(),
            can_replace_mechanism=True,
            feasible_regime=lambda edges, values: edges == frozenset(values),
        )
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["edge_hat"], frozenset(truth))
        self.assertEqual(result["value_hat"], truth)

        expert = query_ctf(scm, "Y", ctf_intervention=truth)[(1,)]
        imitator = query_with_policy(
            scm,
            "Y",
            ctf_intervention=result["value_hat"],
            policies=[result["policy"]],
        )[(1,)]
        self.assertAlmostEqual(expert, imitator, places=12)

    def test_two_edges_from_same_source_recover_distinct_values(self):
        graph = CausalDiagram(
            ["X", "W", "T", "Y"],
            directed_edges=[
                ("X", "W"),
                ("X", "T"),
                ("W", "T"),
                ("T", "Y"),
            ],
        )
        rates = {"U_X": 0.37, "U_W": 0.11, "U_T": 0.09, "U_Y": 0.13}
        domains = {v: (0, 1) for v in graph.V | set(rates)}
        scm = StructuralCausalModel(
            graph,
            {
                "X": lambda d: d["U_X"],
                "W": lambda d: d["X"] ^ d["U_W"],
                "T": lambda d: (d["X"] | d["W"]) ^ d["U_T"],
                "Y": lambda d: d["T"] ^ d["U_Y"],
            },
            P_U=bernoulli_product(rates),
            D=domains,
            more_U=set(rates),
            no_cache=True,
        )
        observed = ("X", "W", "T", "Y")
        truth = {("X", "W"): 1, ("X", "T"): 0}
        natural = population_distribution_from_scm(scm, observed)
        regime = population_distribution_from_scm(
            scm, observed, ctf_intervention=truth
        )
        result = recover_markovian_exact_regime_and_policy(
            graph,
            observed,
            truth,
            natural,
            regime,
            {v: domains[v] for v in observed},
            X="X",
            Y="Y",
            pre_action_readable=(),
            can_replace_mechanism=True,
            feasible_regime=lambda edges, values: edges == frozenset(values),
        )
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["value_hat"], truth)


if __name__ == "__main__":
    unittest.main()
