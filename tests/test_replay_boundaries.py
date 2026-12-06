"""Regression checks for no-effect replay, support and untestable sample CI."""
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "experiments")]

from model import CausalDiagram, StructuralCausalModel
from ctf_intervention import query_ctf
from diagnostic import (UntestableCIError, oracle_from_samples,
                        diagnose_or_abstain, graph_ci_signature,
                        oracle_ci_signature, oracle_from_distribution)
from soft_policy import (cpt_from_distribution, build_imitator_policy_from_distribution,
                         build_imitator_policy, find_regime_pi_backdoor, query_with_policy)
from exact_regime_pipeline import recover_exact_regime_and_policy
from module2_end_to_end import POINT_CASES
import module2_empirical as empirical
import module2_driving as driving
import module2_instrumented_bow as instrumented_bow
import module2_diagnosis_sample as sample_diag
import module2_near_faithfulness as near
import module2_interference as interference
from module2_policy_scope import driving_exact, separation_exact, bow_equal_information


def no_effect_scm():
    graph = CausalDiagram(["X", "W", "Y"], [("X", "W"), ("W", "Y")],
                          [("X", "Y", "U")])
    return StructuralCausalModel(
        graph, {"X": lambda d: d["U"], "W": lambda d: d["X"] ^ d["NW"],
                "Y": lambda d: d["W"] ^ d["U"] ^ d["NY"]},
        P_U=lambda d: .5 * (.1 if d["NW"] else .9) * (.1 if d["NY"] else .9),
        D={v: (0, 1) for v in ("X", "W", "Y", "U", "NW", "NY")},
        more_U={"NW", "NY"}, no_cache=True)


class ReplayBoundaryTests(unittest.TestCase):
    def test_instrumented_bow_replays_recovered_value(self):
        # Force the LP to return the wrong singleton. The replay must use it.
        scm = instrumented_bow.build_bow()
        with patch.object(instrumented_bow, "joint_lp_feasible",
                          side_effect=lambda _natural, _regime, value: value == 0):
            result = instrumented_bow.run_instance(scm, a_true=1)
        self.assertEqual(result["a_hat"], 0)
        self.assertFalse(result["c3_ok"])
        self.assertAlmostEqual(result["c3_gap"], .0704)

    def test_no_effect_counterexample_data_policy(self):
        scm = no_effect_scm()
        regime = {("X", "W"): 0}
        order = ("X", "W")
        p = query_ctf(scm, order, ctf_intervention=regime)
        self.assertIsNone(find_regime_pi_backdoor(scm.G, regime, "X", "Y", observed=order))
        policy, Z = build_imitator_policy_from_distribution(
            scm.G, regime, p, order, scm.D, "X", "Y")
        self.assertEqual(Z, frozenset())
        self.assertEqual(policy.Z, ())
        expert = query_ctf(scm, "Y", ctf_intervention=regime)[(1,)]
        replay = query_with_policy(scm, "Y", ctf_intervention=regime, policies=[policy])[(1,)]
        self.assertAlmostEqual(expert, replay, places=12)
        for edges in ((), tuple(regime)):
            law = query_ctf(scm, order, ctf_intervention={e: 0 for e in edges})
            self.assertTrue(all(mass > 0 for mass in law.values()))
            self.assertEqual(graph_ci_signature(scm.G, order, edges),
                             oracle_ci_signature(order, oracle_from_distribution(law, order)))

    def test_no_effect_oracle_helper(self):
        scm = no_effect_scm()
        policy, Z = build_imitator_policy(scm, [("X", "W")], {("X", "W"): 0}, "X", "Y")
        self.assertEqual(Z, frozenset())
        self.assertAlmostEqual(sum(policy.cpt[()].values()), 1)

    def test_oracle_rejects_mismatched_regime(self):
        with self.assertRaisesRegex(ValueError, "exactly the specified"):
            build_imitator_policy(no_effect_scm(), [], {("X", "W"): 0}, "X", "Y")

    def test_full_pipeline_no_effect(self):
        scm = no_effect_scm()
        order = ("X", "W")
        natural = query_ctf(scm, order)
        regime = query_ctf(scm, order, ctf_intervention={("X", "W"): 0})
        def recover(edges):
            # Data-only identified W_a signature; no generator-side truth input.
            q = sum(p for (x, w), p in regime.items() if w == 1)
            matches = [a for a in (0, 1)
                       if abs(natural[(a, 1)] / sum(natural[(a, w)] for w in (0, 1)) - q) < 1e-10]
            return {"value_hat": {("X", "W"): matches[0]} if len(matches) == 1 else None}
        result = recover_exact_regime_and_policy(
            scm.G, order, [("X", "W")], natural, regime, scm.D,
            "X", "Y", recover, feasible_regime=lambda e, a: True,
            pre_action_readable=(), can_replace_mechanism=True)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["value_hat"], {("X", "W"): 0})

    def test_directed_effect_negative_control(self):
        graph = CausalDiagram(["X", "Y"], [("X", "Y")], [("X", "Y", "U")])
        with self.assertRaisesRegex(ValueError, "C3 unresolved"):
            build_imitator_policy_from_distribution(graph, [], {(0,): .5, (1,): .5},
                                                   ("X",), {"X": (0, 1)}, "X", "Y")

    def test_zero_support_completed(self):
        p = {(0, 0): .48, (1, 0): .12, (0, 1): .08, (1, 1): .32}
        cpt = cpt_from_distribution(p, ("X", "Z"), "X", ("Z",),
                                    {"X": (0, 1), "Z": (0, 1, 2)})
        self.assertAlmostEqual(cpt[(0,)][1], .2)
        self.assertAlmostEqual(cpt[(1,)][1], .8)
        self.assertEqual(cpt[(2,)], {0: .5, 1: .5})

    def test_tiny_positive_support_is_not_zero(self):
        with self.assertRaisesRegex(ValueError, "positive support"):
            cpt_from_distribution({(0, 0): 1 - 1e-14, (1, 1): 1e-14},
                                  ("X", "Z"), "X", ("Z",), {"X": (0, 1), "Z": (0, 1)})

    def test_invalid_population_inputs(self):
        for p in ({}, {(0,): -.1, (1,): 1.1}, {(0,): float("nan")}, {(2,): 1}, {(0,): .5}):
            with self.subTest(p=p), self.assertRaises(ValueError):
                cpt_from_distribution(p, ("X",), "X", (), {"X": (0, 1)})

    def test_illegal_context_not_hidden_by_no_effect(self):
        scm = no_effect_scm()
        for context in (("X",), ("Y",), ("missing",)):
            with self.subTest(context=context), self.assertRaises(ValueError):
                build_imitator_policy_from_distribution(scm.G, [("X", "W")],
                    {(0, 0): .5, (1, 0): .5}, ("X", "W"), scm.D,
                    "X", "Y", candidate_Z=context)

    def test_regime_cannot_target_policy_mechanism(self):
        graph = CausalDiagram(["Z", "X", "Y"], [("Z", "X")])
        with self.assertRaisesRegex(ValueError, "edges into X"):
            build_imitator_policy_from_distribution(graph, [("Z", "X")],
                {(0,): .5, (1,): .5}, ("X",), {"X": (0, 1)}, "X", "Y")

    def test_df_zero_raises(self):
        for data in (np.empty((0, 2), dtype=int), np.zeros((20, 2), dtype=int),
                     np.array([[0, i % 2] for i in range(20)])):
            with self.subTest(shape=data.shape), self.assertRaises(UntestableCIError):
                oracle_from_samples(data, ["X", "W"], {"X": (0, 1), "W": (0, 1)})("X", "W", frozenset())

    def test_df_positive_still_tested(self):
        data = np.tile(np.array([[0, 0], [0, 1], [1, 0], [1, 1]]), (10, 1))
        self.assertTrue(oracle_from_samples(data, ["X", "W"],
                         {"X": (0, 1), "W": (0, 1)})("X", "W", frozenset()))

    def test_abstention_not_empty_compatibility(self):
        graph = CausalDiagram(["X", "W"], [("X", "W")])
        oracle = oracle_from_samples(np.zeros((10, 2)), ["X", "W"], {"X": (0, 1), "W": (0, 1)})
        result = diagnose_or_abstain(graph, ("X", "W"), [("X", "W")], oracle)
        self.assertEqual(result["status"], "ci_untestable")
        self.assertIsNone(result["K"])
        self.assertIsNone(result["E_hat"])

    def test_empirical_caller_stops_before_c2(self):
        with patch("diagnostic.diagnose", side_effect=UntestableCIError("df=0")), \
             patch.object(empirical, "bootstrap_stable_value") as c2:
            result = empirical.run_trial(POINT_CASES[0], 10, 1, .05, 2, .95)
        self.assertTrue(result["ci_untestable"])
        self.assertTrue(result["c1_abstained"])
        self.assertFalse(result["end_to_end_correct"])
        c2.assert_not_called()

    def test_diagnosis_sample_caller_abstains(self):
        with patch("diagnostic.diagnose", side_effect=UntestableCIError("df=0")):
            result = sample_diag._run_trial(sample_diag._teleop_case(), 10, 1, .05)
        self.assertTrue(result["ci_untestable"])
        self.assertIsNone(result["E_hat"])

    def test_near_faithfulness_caller_abstains(self):
        with patch("diagnostic.diagnose", side_effect=UntestableCIError("df=0")):
            result = near.one_setting(10, .1, 2, 1, .05)
        self.assertEqual(result["ci_untestable_rate"], 1)
        self.assertEqual(result["unresolved_rate"], 1)

    def test_interference_callers_abstain(self):
        with patch.object(interference, "_alg1", side_effect=UntestableCIError("df=0")), \
             patch.object(interference, "_naive", side_effect=UntestableCIError("df=0")):
            result = interference._run_trial("test", [], 10, 1)
        self.assertTrue(result["alg1_untestable"])
        self.assertTrue(result["naive_untestable"])
        self.assertIsNone(result["alg1_E_hat"])
        self.assertIsNone(result["naive_E_hat"])

    def test_driving_untestable_no_deployment(self):
        self.assertTrue(np.isnan(driving.g2_ci_pvalue(np.zeros((10, 2), dtype=int), 0, 1, ())))
        with patch.object(driving, "g2_ci_pvalue", return_value=float("nan")):
            result = driving.finite_sample_run(driving.build_driving(), 1, 10, 1, .319215231014144)
        self.assertEqual(result["deployment_count"], 0)
        self.assertEqual(result["ci_untestable_count"], 1)
        self.assertAlmostEqual(result["with_bc_fallback_gap_mean"], result["bc_gap_mean"])

    def test_vectorized_counts_equal_original(self):
        data = np.array([[0, 2], [1, 2], [1, 3], [1, 3]])
        result = empirical.empirical_joint(data, ("A", "B"), {"A": (0, 1), "B": (2, 3)})
        expected = {(0, 2): 1.5 / 6, (0, 3): .5 / 6, (1, 2): 1.5 / 6, (1, 3): 2.5 / 6}
        self.assertEqual(result, expected)

    def test_exact_driving_range(self):
        self.assertEqual(driving_exact()["mix_weight"], "2477376923/4719055000")

    def test_exact_separation_variant(self):
        self.assertTrue(separation_exact()["exact_observed_faithfulness"])

    def test_equal_information_bow(self):
        self.assertEqual(bow_equal_information()["share_both"], [[0, 1]])

    def test_zero_support_policy_preserves_reward(self):
        graph = CausalDiagram(["Z", "X", "Y"], [("Z", "X"), ("Z", "Y"), ("X", "Y")])
        scm = StructuralCausalModel(graph,
            {"Z": lambda d: d["UZ"], "X": lambda d: int(d["Z"] == 1) ^ d["UX"],
             "Y": lambda d: (int(d["Z"] == 1) | d["X"]) ^ d["UY"]},
            P_U=lambda d: (0 if d["UZ"] == 2 else (.6 if d["UZ"] == 0 else .4))
                * (.2 if d["UX"] else .8) * (.1 if d["UY"] else .9),
            D={"Z": (0, 1, 2), "UZ": (0, 1, 2), "X": (0, 1), "Y": (0, 1),
               "UX": (0, 1), "UY": (0, 1)}, more_U={"UZ", "UX", "UY"}, no_cache=True)
        p = query_ctf(scm, ("X", "Z"))
        policy, Z = build_imitator_policy_from_distribution(graph, [], p, ("X", "Z"), scm.D, "X", "Y")
        self.assertEqual(Z, frozenset({"Z"}))
        self.assertEqual(policy.cpt[(2,)], {0: .5, 1: .5})
        self.assertAlmostEqual(query_ctf(scm, "Y")[(1,)],
                               query_with_policy(scm, "Y", policies=[policy])[(1,)], places=12)


if __name__ == "__main__":
    unittest.main()
