import os
import sys
import unittest


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from partial_id_nde import (
    bow_bounds_8state,
    bow_bounds_closed_form,
    bow_joint_feasible_8state,
    identified_edge_values_nde_bow,
    nde_t_bounds,
    signature_compatible_edge_values_nde_bow,
)


class BowSharpnessTests(unittest.TestCase):
    def test_lp_equals_sharp_closed_form(self):
        p_xw = {
            (0, 0): 0.18,
            (0, 1): 0.22,
            (1, 0): 0.14,
            (1, 1): 0.46,
        }
        for a in (0, 1):
            lp = bow_bounds_8state(p_xw, a)
            closed = bow_bounds_closed_form(p_xw, a)
            self.assertAlmostEqual(lp[0], closed[0], places=10)
            self.assertAlmostEqual(lp[1], closed[1], places=10)

    def test_affine_image_handles_negative_slope(self):
        p_xw = {
            (0, 0): 0.30,
            (0, 1): 0.20,
            (1, 0): 0.10,
            (1, 1): 0.40,
        }
        kernel = {
            (0, 0): 0.8,
            (0, 1): 0.2,
            (1, 0): 0.1,
            (1, 1): 0.9,
        }
        q_lo, q_hi = bow_bounds_8state(p_xw, 0)
        expected = sorted((0.8 - 0.6 * q_lo, 0.8 - 0.6 * q_hi))
        actual = nde_t_bounds(p_xw, kernel, a_T=0, a_W=0)
        self.assertAlmostEqual(actual[0], expected[0], places=10)
        self.assertAlmostEqual(actual[1], expected[1], places=10)

    def test_joint_regime_signature_distinguishes_edge_value(self):
        p_natural_xw = {
            (0, 0): 0.40,
            (0, 1): 0.10,
            (1, 0): 0.30,
            (1, 1): 0.20,
        }
        p_regime_xw = {
            (0, 0): 0.15,
            (0, 1): 0.35,
            (1, 0): 0.30,
            (1, 1): 0.20,
        }
        self.assertFalse(
            bow_joint_feasible_8state(p_natural_xw, p_regime_xw, 0)
        )
        self.assertTrue(
            bow_joint_feasible_8state(p_natural_xw, p_regime_xw, 1)
        )

    def test_xwt_certificate_refines_wt_outer_set(self):
        p_natural_xw = {
            (0, 0): 0.40,
            (0, 1): 0.10,
            (1, 0): 0.30,
            (1, 1): 0.20,
        }
        p_regime_xw = {
            (0, 0): 0.15,
            (0, 1): 0.35,
            (1, 0): 0.30,
            (1, 1): 0.20,
        }
        kernel = {
            (0, 0): 0.10,
            (0, 1): 0.20,
            (1, 0): 0.70,
            (1, 1): 0.80,
        }

        p_natural = {}
        p_regime = {}
        for x in (0, 1):
            for w in (0, 1):
                for t in (0, 1):
                    p_t_nat = kernel[(x, w)]
                    p_natural[(x, w, t)] = p_natural_xw[(x, w)] * (
                        p_t_nat if t else 1.0 - p_t_nat
                    )
                    p_t_reg = kernel[(0, w)]
                    p_regime[(x, w, t)] = p_regime_xw[(x, w)] * (
                        p_t_reg if t else 1.0 - p_t_reg
                    )

        exact_rows = identified_edge_values_nde_bow(
            p_natural,
            p_regime,
            ("X", "W", "T"),
        )
        exact = [
            (row["a_T"], row["a_W"])
            for row in exact_rows
            if row["compatible"]
        ]
        self.assertEqual(exact, [(0, 1)])

        restricted_rows = signature_compatible_edge_values_nde_bow(
            p_natural,
            p_regime,
            ("X", "W", "T"),
        )
        restricted = [
            (row["a_T"], row["a_W"])
            for row in restricted_rows
            if row["compatible"]
        ]
        self.assertIn((0, 1), restricted)
        self.assertGreaterEqual(len(restricted), len(exact))


if __name__ == "__main__":
    unittest.main()
