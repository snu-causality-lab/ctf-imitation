"""Release checks: CI decisions at small probability mass, declared domains, rerun outputs."""
import csv
from itertools import product
from math import isclose
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments'), str(ROOT / 'experiments' / 'rebuttal')]
import deployment_sensitivity as sensitivity
import driving_followup
import module2_driving as driving
from diagnostic import (UnresolvedCIError, UntestableCIError, diagnose_or_abstain,
                        oracle_from_distribution)
from exact_regime_pipeline import (
    recover_exact_regime_and_policy,
    recover_markovian_exact_regime_and_policy,
)
from model import CausalDiagram
from partial_id_nde import (
    bow_bounds_8state,
    bow_bounds_closed_form,
    bow_joint_feasible_8state,
    conditional_t1_given_xw,
    identified_edge_values_nde_bow,
    signature_compatible_edge_values_nde_bow,
)
from regime_recovery import edge_g_formula_distribution, recover_edge_values_markovian

ORDER = ('A', 'B')
EDGE = ('A', 'B')
DOMAINS = {'A': (0, 1), 'B': (0, 1)}
EMPTY = frozenset()


def rare_cause(q, b_given_a=(.1, .9)):
    """P(A=1)=q and P(B=1|A=a)=b_given_a[a]; every mass is positive."""
    return {(a, b): (q if a else 1 - q) * (b_given_a[a] if b else 1 - b_given_a[a])
            for a in (0, 1) for b in (0, 1)}


def recover(law, **options):
    return recover_markovian_exact_regime_and_policy(
        CausalDiagram(ORDER, [EDGE]), ORDER, [EDGE], law, law, DOMAINS, 'A', 'B',
        feasible_regime=lambda edges, values: True, pre_action_readable=(),
        can_replace_mechanism=True, **options)


class RareValueDependence(unittest.TestCase):
    def test_strong_dependence_on_a_rare_value_is_not_independence(self):
        # P(B=1|A=0)=.1 and P(B=1|A=1)=.9, yet P(a,b)-P(a)P(b) is about 8e-12.
        law = rare_cause(1e-11)
        self.assertTrue(all(mass > 0 for mass in law.values()))
        with self.assertRaises(UnresolvedCIError):
            oracle_from_distribution(law, ORDER, DOMAINS)('A', 'B', EMPTY)
        self.assertFalse(oracle_from_distribution(law, ORDER, DOMAINS, atol=1e-14)('A', 'B', EMPTY))

    def test_pipeline_does_not_report_success_for_the_wrong_edge(self):
        # No edge is cut: natural and regime laws coincide and A -> B is intact.
        law = rare_cause(1e-11)
        held = recover(law)
        self.assertEqual(held['status'], 'c1_unresolved')
        self.assertNotIn('edge_hat', held)
        self.assertIsNone(held['policy'])
        resolved = recover(law, ci_atol=1e-14)
        self.assertEqual((resolved['status'], resolved['edge_hat'], resolved['value_hat']),
                         ('success', frozenset(), {}))

    def test_rarer_values_are_held_and_never_misjudged(self):
        for q in (1e-3, 1e-6, 1e-9):
            with self.subTest(q=q):
                self.assertEqual(recover(rare_cause(q))['edge_hat'], frozenset())
        for q in (1e-11, 1e-14, 1e-30):
            with self.subTest(q=q):
                self.assertEqual(recover(rare_cause(q))['status'], 'c1_unresolved')

    def test_independence_with_a_rare_value_is_still_independence(self):
        # B ignores A, so the law is the one a cut A -> B would produce.
        for q in (1e-3, 1e-11, 1e-30):
            law = rare_cause(q, b_given_a=(.1, .1))
            with self.subTest(q=q):
                self.assertTrue(oracle_from_distribution(law, ORDER, DOMAINS)('A', 'B', EMPTY))
                result = recover(law)
                self.assertEqual(result['edge_hat'], frozenset({EDGE}))
                self.assertIn(result['status'], ('c2_ambiguous', 'c2_unsupported'))

    def test_dependence_confined_to_a_rare_stratum(self):
        # A and B are independent given S=0 and equal given S=1, with P(S=1)=1e-11.
        order = ('A', 'B', 'S')
        rare = 1e-11
        law = {(a, b, 0): (1 - rare) / 4 for a in (0, 1) for b in (0, 1)}
        law.update({(0, 0, 1): rare / 2, (1, 1, 1): rare / 2})
        oracle = oracle_from_distribution(law, order)
        with self.assertRaises(UnresolvedCIError):
            oracle('A', 'B', frozenset({'S'}))

    def test_abstaining_callers_treat_it_as_unknown(self):
        self.assertTrue(issubclass(UnresolvedCIError, UntestableCIError))
        graph = CausalDiagram(ORDER, [EDGE])
        result = diagnose_or_abstain(graph, ORDER, [EDGE],
                                     oracle_from_distribution(rare_cause(1e-11), ORDER, DOMAINS))
        self.assertEqual(result['status'], 'ci_untestable')
        self.assertIsNone(result['E_hat'])


class DeclaredDomains(unittest.TestCase):
    def test_mass_outside_a_declared_domain_is_rejected(self):
        graph = CausalDiagram(ORDER, [EDGE])
        law = {(0, 0): .25, (0, 1): .25, (1, 0): .25, (1, 1): .25}
        narrow = {'A': (0,), 'B': (0, 1)}
        b_constant = {(0, 0): .5, (1, 0): .5}
        calls = [lambda: edge_g_formula_distribution(graph, law, ORDER, narrow, {}),
                 lambda: recover_edge_values_markovian(graph, [], law, law, ORDER, narrow),
                 lambda: recover_edge_values_markovian(graph, [], b_constant, law, ORDER,
                                                       {'A': (0, 1), 'B': (0,)}),
                 lambda: oracle_from_distribution(law, ORDER, narrow)]
        for call in calls:
            with self.assertRaisesRegex(ValueError, 'outside the declared domains'):
                call()
        zero_outside = {(0, 0): .5, (0, 1): .5, (1, 0): 0., (1, 1): 0.}
        self.assertEqual(edge_g_formula_distribution(graph, zero_outside, ORDER, narrow, {}),
                         {(0, 0): .5, (0, 1): .5})

    def test_bow_inputs_must_be_finite_and_binary(self):
        valid = {(0, 0): .4, (0, 1): .1, (1, 0): .1, (1, 1): .4}
        bad_laws = [{**valid, (1, 1): float('nan')}, {**valid, (1, 1): float('inf')},
                    {**valid, (2, 0): .3}]
        for law in bad_laws:
            for call in (lambda: bow_bounds_closed_form(law, 0), lambda: bow_bounds_8state(law, 0),
                         lambda: bow_joint_feasible_8state(valid, law, 0)):
                with self.subTest(law=law), self.assertRaises(ValueError):
                    call()
        lower, upper = bow_bounds_closed_form({**valid, (2, 0): 0.}, 1)
        self.assertAlmostEqual(lower, .4)
        self.assertAlmostEqual(upper, .9)

    def test_custom_c2_rejects_natural_mass_outside_domain(self):
        graph = CausalDiagram(ORDER, [EDGE])
        regime = rare_cause(.5, b_given_a=(.1, .1))
        with self.assertRaisesRegex(ValueError, 'outside the declared domains'):
            recover_exact_regime_and_policy(
                graph, ORDER, [EDGE], {(0, 0): .9, (2, 1): .1}, regime,
                DOMAINS, 'A', 'B', lambda edges: {'value_hat': {EDGE: 1}},
                feasible_regime=lambda edges, values: True,
                pre_action_readable=(), can_replace_mechanism=True,
            )

    def test_custom_c2_rejects_injected_values_outside_domain(self):
        graph = CausalDiagram(ORDER, [EDGE])
        natural = rare_cause(.5)
        regime = rare_cause(.5, b_given_a=(.1, .1))
        invalid = {EDGE: 2}
        for candidates in (
            {'value_hat': invalid},
            {'compatible_values': [invalid]},
            {'compatible_values': [], 'unsupported_values': [invalid]},
        ):
            with self.subTest(candidates=candidates), self.assertRaisesRegex(
                ValueError, 'outside the domain of A',
            ):
                recover_exact_regime_and_policy(
                    graph, ORDER, [EDGE], natural, regime, DOMAINS, 'A', 'B',
                    lambda edges: candidates,
                    feasible_regime=lambda edges, values: True,
                    pre_action_readable=(), can_replace_mechanism=True,
                )

    def test_bow_signatures_reject_nonbinary_outcome_mass(self):
        order = ('X', 'W', 'T')
        binary = dict.fromkeys(product((0, 1), repeat=3), 1 / 8)
        nonbinary = dict.fromkeys(product((0, 1), (0, 1), (0, 1, 2)), 1 / 12)
        with self.assertRaisesRegex(ValueError, 'outside the binary domains'):
            conditional_t1_given_xw(nonbinary, order)
        for recover_values in (
            signature_compatible_edge_values_nde_bow,
            identified_edge_values_nde_bow,
        ):
            for input_name, natural, regime in (
                ('natural', nonbinary, binary),
                ('regime', binary, nonbinary),
            ):
                with self.subTest(function=recover_values.__name__, input=input_name):
                    with self.assertRaisesRegex(ValueError, 'outside the binary domains'):
                        recover_values(natural, regime, order)


class SensitivityOutput(unittest.TestCase):
    def test_rerun_writes_away_from_the_stored_reference(self):
        self.assertTrue(sensitivity.REFERENCE.is_file())
        self.assertNotEqual(sensitivity.DEFAULT_OUTPUT.resolve(), sensitivity.REFERENCE.resolve())
        self.assertEqual(sensitivity.DEFAULT_OUTPUT.parent, ROOT / 'experiments' / 'outputs')

    def test_fresh_evaluation_reproduces_the_stored_reference(self):
        with sensitivity.REFERENCE.open(newline='', encoding='utf-8') as stream:
            stored = list(csv.DictReader(stream))
        fresh = sensitivity.evaluate()
        self.assertEqual(len(fresh), len(stored))
        for new, old in zip(fresh, stored):
            self.assertEqual(new['condition'], old['condition'])
            for column, value in new.items():
                if column != 'condition':
                    self.assertAlmostEqual(value, float(old[column]), places=12)


class StoredSamples(unittest.TestCase):
    def test_a_stored_driving_trial_regenerates(self):
        # The samples come from NumPy's multinomial sampler. NumPy 2.5 returns
        # other draws for a small share of seeds, and this trial is one of them:
        # there it abstains, which turns the 192 stored deployments into 191.
        records = ROOT / 'rebuttal_results' / 'driving_n20000_seed20261025.csv'
        with records.open(newline='', encoding='utf-8') as stream:
            stored = next(row for row in csv.DictReader(stream) if row['trial'] == '12')
        scm = driving.build_driving()
        rng = np.random.default_rng([20261025, 12])
        natural = driving.sample_ctf(scm, 20000, user_order=driving.ORDER, rng=rng).astype(int)
        regime = driving.sample_ctf(scm, 20000, ctf_intervention={driving.EDGE: driving.INJECTED},
                                    user_order=driving.ORDER, rng=rng).astype(int)
        deploy, selected, robust_p, decisive_p = driving_followup.estimate(driving, natural, regime)
        same = ((int(deploy), selected) == (int(stored['deploy']), int(stored['c2_selected']))
                and isclose(robust_p, float(stored['robust_p']), rel_tol=1e-9)
                and isclose(decisive_p, float(stored['decisive_p']), rel_tol=1e-9))
        if not same and tuple(int(part) for part in np.__version__.split('.')[:2]) >= (2, 5):
            self.skipTest(f'NumPy {np.__version__} draws other multinomial samples than the stored '
                          'records; see "Random streams" in the README')
        self.assertTrue(same, (deploy, selected, robust_p, decisive_p))


if __name__ == '__main__':
    unittest.main()
