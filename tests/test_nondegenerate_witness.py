"""Regression test for the appendix non-degenerate strict witness."""

import os
import sys
import unittest


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from module2_nondegenerate_witness import verify


class NondegenerateWitnessTests(unittest.TestCase):
    def test_reported_exact_witness_values(self):
        result = verify()
        self.assertTrue(result["natural_faithful"])
        self.assertTrue(result["regime_faithful"])
        self.assertEqual(result["distinct_policy_rewards"], 4)
        self.assertLess(result["replay_gap"], 1e-12)


if __name__ == "__main__":
    unittest.main()
