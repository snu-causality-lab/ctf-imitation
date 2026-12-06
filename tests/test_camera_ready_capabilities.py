"""Population support, joint capabilities and selective deployment boundaries."""
from itertools import product
from pathlib import Path
from unittest.mock import patch
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments'), str(ROOT / 'experiments/rebuttal')]
from ctf_intervention import certify_agent_feasible_regime
from diagnostic import oracle_from_distribution
from exact_regime_pipeline import recover_exact_regime_and_policy, recover_markovian_exact_regime_and_policy
from model import CausalDiagram
from regime_recovery import distribution_distance, recover_edge_values_markovian, validate_distribution
from soft_policy import find_replay_policy_context
import driving_followup
import module2_driving as driving


class CameraReadyCapabilities(unittest.TestCase):
    def setUp(self):
        self.order = ('A', 'B', 'C')
        self.edges = (('A', 'B'), ('A', 'C'))
        self.graph = CausalDiagram(self.order, self.edges)
        self.law = {row: 1/8 for row in product((0, 1), repeat=3)}
        self.domains = {name: (0, 1) for name in self.order}

    def pipeline(self, **capabilities):
        return recover_markovian_exact_regime_and_policy(
            self.graph, self.order, self.edges, self.law, self.law, self.domains,
            'A', 'B', **capabilities)

    def test_correlated_randomizers_filter_before_uniqueness(self):
        def same_value(edges, values):
            return values[self.edges[0]] == values[self.edges[1]]
        result = self.pipeline(expert_feasible_regime=same_value)
        self.assertEqual(result['status'], 'c2_ambiguous')
        self.assertEqual([tuple(row.values()) for row in result['c2']['compatible_values']], [(0, 0), (1, 1)])
        calls = []
        one = self.pipeline(expert_feasible_regime=lambda e, v: all(a == 0 for a in v.values()),
                            feasible_regime=lambda e, v: calls.append(dict(v)) or False)
        self.assertEqual(one['status'], 'imitator_infeasible')
        self.assertEqual(calls, [dict.fromkeys(self.edges, 0)])
        self.assertEqual(self.pipeline(expert_feasible_regime=lambda e, v: False)['status'], 'c2_no_candidate')
        self.assertEqual(self.pipeline(feasible_edge_set=lambda e: False)['status'], 'c1_no_candidate')
        bow = CausalDiagram(('X', 'W'), [('X', 'W')], [('X', 'W', 'U')])
        dependent = {(0, 0): .4, (0, 1): .1, (1, 0): .1, (1, 1): .4}
        ambiguous = recover_markovian_exact_regime_and_policy(bow, ('X', 'W'), [('X', 'W')],
            dependent, dependent, {v: (0, 1) for v in bow.V}, 'X', 'W')
        self.assertEqual(ambiguous['status'], 'c1_ambiguous')
        self.assertEqual(len(ambiguous['c1']['compatible_edge_sets']), 2)

    def test_custom_value_scorer_filters_complete_outer_set(self):
        options = [dict(zip(self.edges, pair)) for pair in product((0, 1), repeat=2)]
        def scorer(edges):
            return {'compatible_values': options, 'value_hat': None}
        result = recover_exact_regime_and_policy(self.graph, self.order, self.edges,
            self.law, self.law, self.domains, 'A', 'B', scorer,
            expert_feasible_regime=lambda e, v: v == options[-1])
        self.assertEqual(result['value_hat'], options[-1])
        self.assertEqual(result['status'], 'imitator_feasibility_unchecked')

    def test_missing_row_cannot_turn_single_known_match_into_certificate(self):
        order = ('A', 'B')
        edge = ('A', 'B')
        graph = CausalDiagram(order, [edge]); domains = {v: (0, 1) for v in order}
        natural = {(0, 0): .5, (0, 1): .5}
        def recover(**kwargs):
            return recover_edge_values_markovian(graph, [edge], natural, natural, order, domains, **kwargs)
        result = recover()
        self.assertEqual(result['unsupported_values'], [{edge: 1}])
        self.assertEqual(result['compatible_values'], [{edge: 0}])
        self.assertIsNone(result['value_hat'])
        self.assertEqual(recover(expert_feasible_regime=lambda e, v: v[edge] == 0)['value_hat'], {edge: 0})
        pipeline = recover_markovian_exact_regime_and_policy(graph, order, [edge], natural, natural, domains, 'A', 'B')
        self.assertEqual(pipeline['status'], 'c2_unsupported')

    def test_bad_mass_is_rejected_before_ci_or_distance(self):
        for mass in (float('nan'), float('inf'), -1e-15):
            law = {(0,): 1., (1,): mass}
            for f in [lambda: validate_distribution(law, ('A',)),
                      lambda: distribution_distance(law, {(0,): 1.}),
                      lambda: oracle_from_distribution(law, ('A',))]:
                with self.subTest(mass=mass), self.assertRaises(ValueError):
                    f()

    def test_edge_operations_do_not_certify_joint_access_or_support(self):
        capabilities = dict(observed_variables=self.order, select_available=lambda: True,
                            ctf_rand_available=lambda e: True, read_available=lambda v: True)
        concrete = dict(zip(self.edges, (0, 1)))
        with self.assertRaisesRegex(ValueError, 'Joint use'):
            certify_agent_feasible_regime(self.graph, concrete, jointly_available=lambda v: len(v) == 1,
                                          joint_support=lambda v: True, **capabilities)
        with self.assertRaisesRegex(ValueError, 'joint support'):
            certify_agent_feasible_regime(self.graph, concrete, jointly_available=lambda v: True,
                                          joint_support=lambda v: len(set(v.values())) == 1, **capabilities)

    def test_policy_requires_physical_access(self):
        common = dict(expert_feasible_regime=lambda e, v: all(a == 0 for a in v.values()),
                      feasible_regime=lambda e, v: True)
        self.assertEqual(self.pipeline(**common)['status'], 'policy_capabilities_unchecked')
        rejected = self.pipeline(**common, pre_action_readable=(), can_replace_mechanism=False)
        self.assertEqual(rejected['status'], 'policy_mechanism_unavailable')
        graph = CausalDiagram(('Z', 'X', 'Y'), [('Z', 'X'), ('Z', 'Y'), ('X', 'Y')])
        self.assertEqual(find_replay_policy_context(graph, [], 'X', 'Y', candidate_Z=('Z',), pre_action_readable=('Z',)), {'Z'})
        self.assertIsNone(find_replay_policy_context(graph, [], 'X', 'Y', candidate_Z=('Z',), pre_action_readable=()))

    def test_driving_tie_abstains_after_positive_ci_gate(self):
        data = np.asarray(list(product((0, 1), repeat=len(driving.ORDER))))
        details = {}
        with patch.object(driving, 'g2_ci_pvalue', side_effect=[.5, .001]):
            deployed, value, _, _ = driving_followup.estimate(driving, data, data, details)
        self.assertFalse(deployed)
        self.assertIsNone(value)
        self.assertEqual(details, {'c1_gate': 1, 'c2_tv_margin': 0., 'c2_tie': 1})
        self.assertEqual(driving.unique_driving_value((0., 1e-12)), (None, 1e-12))
