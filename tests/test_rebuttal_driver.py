"""Check that the added reporting harness preserves untestable-CI abstention."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import unittest


script = Path(__file__).resolve().parents[1] / "experiments/rebuttal/driving_followup.py"
spec = importlib.util.spec_from_file_location("rebuttal_driving_followup", script)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


class RebuttalDriverTests(unittest.TestCase):
    def test_untestable_ci_stops_before_value_estimation(self):
        for p_values in ((float("nan"), .001), (.5, float("nan"))):
            with self.subTest(p_values=p_values):
                values = iter(p_values)
                oracle = SimpleNamespace(
                    ORDER=("V", "W", "X", "Y", "R", "T"),
                    ALPHA=.05,
                    g2_ci_pvalue=lambda *args: next(values),
                )
                # None cannot be indexed by C2; returning proves that it is skipped.
                deploy, selected, _, _ = driver.estimate(oracle, None, None)
                self.assertFalse(deploy)
                self.assertIsNone(selected)

    def test_empty_ci_denominator_is_reported_as_unknown(self):
        result = driver.wilson(0, 0)
        self.assertEqual(result["n"], 0)
        self.assertIsNone(result["rate"])
        self.assertIsNone(result["ci95_wilson"])
