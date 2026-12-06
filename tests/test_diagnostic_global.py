import os
import sys
import unittest


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model import CausalDiagram
from diagnostic import diagnose, find_diagnostic_tests, oracle_from_regime_graph


class GlobalDiagnosisTests(unittest.TestCase):
    def test_collective_signature_recovers_edges_without_single_edge_tests(self):
        graph = CausalDiagram(
            ["Z", "X", "L1", "L2", "W"],
            directed_edges=[
                ("Z", "X"),
                ("Z", "W"),
                ("X", "L1"),
                ("L1", "W"),
                ("X", "L2"),
                ("L2", "W"),
            ],
        )
        candidates = [("X", "L1"), ("X", "L2")]
        observed = ["Z", "X", "W"]

        self.assertEqual(find_diagnostic_tests(graph, observed, candidates[0]), [])
        self.assertEqual(find_diagnostic_tests(graph, observed, candidates[1]), [])

        result = diagnose(
            graph,
            observed,
            candidates,
            oracle_from_regime_graph(graph, candidates),
        )
        self.assertEqual(result["E_hat"], frozenset(candidates))
        self.assertEqual(result["compatible_edge_sets"], [frozenset(candidates)])
        self.assertEqual(result["robust"], [])

    def test_global_search_returns_full_ci_equivalence_class(self):
        graph = CausalDiagram(
            ["Z", "X", "L", "W"],
            directed_edges=[
                ("Z", "X"),
                ("Z", "W"),
                ("X", "L"),
                ("L", "W"),
            ],
        )
        candidates = [("X", "L"), ("L", "W")]
        truth = [("L", "W")]
        result = diagnose(
            graph,
            ["Z", "X", "W"],
            candidates,
            oracle_from_regime_graph(graph, truth),
        )
        self.assertIsNone(result["E_hat"])
        self.assertEqual(
            set(result["compatible_edge_sets"]),
            {
                frozenset({("X", "L")}),
                frozenset({("L", "W")}),
                frozenset(candidates),
            },
        )


if __name__ == "__main__":
    unittest.main()
