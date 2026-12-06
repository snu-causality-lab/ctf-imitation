"""Regression tests for the reported driving-domain comparison."""

import os
import sys
import unittest


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from module2_driving import build_driving, population_run


class DrivingClaimTests(unittest.TestCase):
    def test_pipeline_matches_expert_and_exceeds_reported_baselines(self):
        result = population_run(build_driving(), full_signature=False)
        self.assertLess(result["natural"], result["expert"])
        self.assertLess(result["best_do"], result["expert"])
        self.assertLess(result["policy_on_w"], result["expert"])
        self.assertLess(result["pipeline_gap"], 1e-12)


if __name__ == "__main__":
    unittest.main()
