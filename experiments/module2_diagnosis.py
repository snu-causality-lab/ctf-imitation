"""Graph-oracle regression examples for CI diagnosis.

Each instance builds the causal diagram, fixes a true modified edge set
E*, and compares candidate graphs with the CI signature of the cut graph
on the observed variables. The oracle and candidates use the same graphical
separation implementation. The independent point fixture tests diagnosis
against explicit probability tables. Robust single-edge tests are a fast path. The
``collective`` case has no single-edge diagnostic test at all and is
recoverable only by the global phase.

Usage
-----
  python experiments/module2_diagnosis.py
  python experiments/module2_diagnosis.py --case insufficiency
"""
from __future__ import annotations
import argparse
import os
import sys
from dataclasses import dataclass
from typing import Iterable, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model import CausalDiagram
from diagnostic import diagnose, oracle_from_regime_graph


Edge = Tuple[str, str]


# -----------------------------------------------------------------------------
# Cases
# -----------------------------------------------------------------------------

@dataclass
class Case:
    name: str
    paper_ref: str
    graph: CausalDiagram
    O: List[str]
    candidate_edges: List[Edge]
    true_E_star: List[Edge]
    expected_kind: str   # "point" | "equivalence" | "undiagnosable"
    notes: str = ""


def _teleop_case() -> Case:
    """Tele-op (Fig. fig:example_b): all variables observed, direct test on X->W."""
    G = CausalDiagram(
        ["Z", "X", "W", "Y"],
        directed_edges=[
            ("Z", "X"), ("Z", "W"), ("Z", "Y"),
            ("X", "Y"), ("X", "W"), ("W", "Y"),
        ],
    )
    return Case(
        name="Tele-op (direct test)",
        paper_ref="fig:example_b",
        graph=G,
        O=["Z", "X", "W", "Y"],
        candidate_edges=[("X", "W")],
        true_E_star=[("X", "W")],
        expected_kind="point",
        notes="Both endpoints observed; direct test X _||_ W | {Z} suffices.",
    )


def _insufficiency_case() -> Case:
    """Strict-separation witness (Fig. fig:ext-imitatable): L latent; recover L->W via
    indirect test W _||_ Z1 | {X, Z2}.  This is the worked indirect example of §4.
    """
    G = CausalDiagram(
        ["Z1", "Z2", "X", "L", "W", "Y"],
        directed_edges=[
            ("Z1", "X"), ("Z1", "L"), ("Z2", "W"), ("Z2", "Y"),
            ("L", "X"), ("L", "W"), ("X", "W"), ("X", "Y"), ("W", "Y"),
        ],
        bidirected_edges=[("Z1", "Z2", "U_12")],
    )
    return Case(
        name="Strict-separation witness (indirect test)",
        paper_ref="fig:ext-imitatable",
        graph=G,
        O=["Z1", "Z2", "X", "W"],   # L, Y latent
        candidate_edges=[("L", "W")],
        true_E_star=[("L", "W")],
        expected_kind="point",
        notes="L latent (no direct test). Indirect W _||_ Z1 | {X, Z2} pinpoints L->W.",
    )


def _interference_case() -> Case:
    """Interference example (Fig. fig:interference-example): L latent, candidates
    e1=X->L and e2=L->W share the indirect test X _||_ W | Z, so {e1}, {e2}, and
    {e1, e2} are all CI-equivalent --- a (C1)(iii) failure.
    """
    G = CausalDiagram(
        ["Z", "X", "L", "W"],
        directed_edges=[
            ("Z", "X"), ("Z", "W"), ("X", "L"), ("L", "W"),
        ],
    )
    return Case(
        name="Interference example ((C1)(iii) failure)",
        paper_ref="fig:interference-example",
        graph=G,
        O=["Z", "X", "W"],   # L latent
        candidate_edges=[("X", "L"), ("L", "W")],
        true_E_star=[("L", "W")],
        expected_kind="equivalence",
        notes="L latent; both candidates share X _||_ W | Z. CI cannot disambiguate.",
    )


def _collective_case() -> Case:
    """Two parallel latent paths: neither edge is visible alone, but severing
    both creates X _||_ W | Z.  This is the minimal collective-signature case.
    """
    G = CausalDiagram(
        ["Z", "X", "L1", "L2", "W"],
        directed_edges=[
            ("Z", "X"), ("Z", "W"),
            ("X", "L1"), ("L1", "W"),
            ("X", "L2"), ("L2", "W"),
        ],
    )
    edges = [("X", "L1"), ("X", "L2")]
    return Case(
        name="Collective multi-edge signature",
        paper_ref="app:diagnosis-full",
        graph=G,
        O=["Z", "X", "W"],
        candidate_edges=edges,
        true_E_star=edges,
        expected_kind="point",
        notes=("No single-edge test exists. Removing both parallel paths "
               "creates X _||_ W | Z, so global enumeration is unique."),
    )


CASES = {
    "teleop":        _teleop_case,
    "insufficiency": _insufficiency_case,
    "interference":  _interference_case,
    "collective":     _collective_case,
}


# -----------------------------------------------------------------------------
# Pretty-printer
# -----------------------------------------------------------------------------

def _fmt_edge(e: Edge) -> str:
    return f"{e[0]}->{e[1]}"


def _fmt_edge_set(edges: Iterable[Edge]) -> str:
    es = sorted(edges)
    return "{" + ", ".join(_fmt_edge(e) for e in es) + "}" if es else "{}"


def run_case(case: Case) -> None:
    print("=" * 78)
    print(f"  {case.name}    [{case.paper_ref}]")
    print("=" * 78)
    print(f"Notes : {case.notes}")
    print(f"V     : {sorted(case.graph.V)}")
    print(f"O     : {sorted(case.O)}")
    print(f"E*    : {_fmt_edge_set(case.true_E_star)}")
    print(f"Cand. : {_fmt_edge_set(case.candidate_edges)}")
    print()

    oracle = oracle_from_regime_graph(case.graph, case.true_E_star)
    out = diagnose(case.graph, case.O, case.candidate_edges, oracle)

    print(f"  Tests built per edge:")
    for e, (C, D, S) in out["tests"].items():
        kind = "direct" if {C, D} == set(e) else "indirect"
        print(f"    {_fmt_edge(e):<10} {kind:<8} {C} _||_ {D} | {sorted(S)}")
    if out["U_undiag"]:
        print(f"  U_undiag       : {_fmt_edge_set(out['U_undiag'])}")

    print(f"  Robust         : {[_fmt_edge(e) for e in out['robust']]}")
    print(f"  Non-robust     : {[_fmt_edge(e) for e in out['non_robust']]}")
    if out["components"]:
        print(f"  Components     : "
              f"{[[_fmt_edge(e) for e in sorted(c)] for c in out['components']]}")
    recovered = out["E_hat"]
    print(f"  E_hat (recov.) : "
          f"{_fmt_edge_set(recovered) if recovered is not None else 'not unique'}")
    print("  Global K       : "
          + ", ".join(_fmt_edge_set(edge_set)
                      for edge_set in out["compatible_edge_sets"]))

    # Verdict
    true_set = frozenset(case.true_E_star)
    rec_set = out["E_hat"]
    compatible = out["compatible_edge_sets"]
    if case.expected_kind == "point":
        ok = rec_set == true_set and compatible == [true_set]
        verdict = "OK (point recovery)" if ok else "MISMATCH"
    elif case.expected_kind == "equivalence":
        ok = rec_set is None and len(compatible) > 1 and true_set in compatible
        verdict = ("OK ((C1)(iii) failure: equivalence class "
                   "contains the truth)") if ok else "MISMATCH"
    elif case.expected_kind == "undiagnosable":
        ok = bool(out["U_undiag"]) and not rec_set
        verdict = "OK (CI-undiagnosable as expected)" if ok else "MISMATCH"
    else:
        verdict = "?"
    print(f"  Verdict        : {verdict}")
    print()


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end demo of diagnose() on three graphs.")
    parser.add_argument("--case", choices=list(CASES) + ["all"], default="all",
                        help="which case to run (default: all)")
    args = parser.parse_args()

    keys = list(CASES) if args.case == "all" else [args.case]
    for k in keys:
        run_case(CASES[k]())


if __name__ == "__main__":
    main()
