"""Check a complete three-node example against hand-tabulated population laws."""
from itertools import combinations, product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diagnostic import oracle_from_distribution
from exact_regime_pipeline import recover_markovian_exact_regime_and_policy
from model import CausalDiagram


ORDER = ("X", "W", "Y")
BITS = (0, 1)
TARGET = ("X", "W")
# P(X=1)=1/4, P(W=1|X)=(1,3)/4. The four entries below are
# P(Y=1|X,W) in lexicographic order. The regime changes only W's input.
REWARD = ((1 / 8, 4 / 8), (3 / 8, 7 / 8))
NATURAL = (63, 9, 12, 12, 5, 3, 3, 21)
CUT_ZERO = (63, 9, 12, 12, 15, 9, 1, 7)
CUT_ONE = (21, 3, 36, 36, 5, 3, 3, 21)


def joint(counts):
    return dict(zip(product(BITS, repeat=3), (count / 128 for count in counts)))


class IndependentPointFixtureTests(unittest.TestCase):
    def test_data_only_replay_against_explicit_tables(self):
        graph = CausalDiagram(ORDER, directed_edges=[TARGET, ("X", "Y"), ("W", "Y")])
        domains = dict.fromkeys(ORDER, BITS)
        # The intact triangle has no CIs. After the cut the only pairwise
        # CI is X independent of W without conditioning on their common child.
        for counts, expected_value, expected_reward in (
            (NATURAL, None, 45 / 128),
            (CUT_ZERO, 0, 37 / 128),
            (CUT_ONE, 1, 63 / 128),
        ):
            with self.subTest(value=expected_value):
                observed = joint(counts)
                oracle = oracle_from_distribution(observed, ORDER, domains)
                for a, b in combinations(ORDER, 2):
                    for given in (frozenset(), frozenset(ORDER) - {a, b}):
                        independent = expected_value is not None and (a, b) == TARGET and not given
                        self.assertEqual(oracle(a, b, given), independent)
                # All candidates and both knob values are physically allowed.
                # The estimator receives the two tables, never the generating cut.
                result = recover_markovian_exact_regime_and_policy(
                    graph, ORDER, (TARGET,), joint(NATURAL), observed, domains,
                    X="X", Y="Y", candidate_Z=(), pre_action_readable=(),
                    can_replace_mechanism=True,
                    feasible_regime=lambda edges, values: edges == frozenset(values),
                )
                self.assertEqual(result["status"], "success")
                installed = result["value_hat"]
                self.assertEqual(installed, {} if expected_value is None else {TARGET: expected_value})
                self.assertEqual(result["Z"], frozenset())
                # Score the actual policy and installed input using the
                # external outcome table, independently of the SCM simulator.
                replay_reward = 0.0
                for x in BITS:
                    p_w = (1 / 4, 3 / 4)[installed.get(TARGET, x)]
                    replay_reward += result["policy"].prob(x, ()) * (
                        (1 - p_w) * REWARD[x][0] + p_w * REWARD[x][1]
                    )
                self.assertEqual(replay_reward, expected_reward)


if __name__ == "__main__":
    unittest.main()
