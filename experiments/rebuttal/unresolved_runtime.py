"""Bounded exact-C1 timing with fixed graph/observations and varying unresolved edges.

Only the two endpoints of a ten-node directed chain are observed. Cutting any
nonempty subset of candidate chain edges separates them; an empty cut does not.
Thus the independent reference answer is every nonempty candidate subset. With
at least two candidate edges, no single-edge diagnostic test is robust to all
other candidate cuts, and every candidate remains for global enumeration.
This is an ambiguity/cost example, not large-graph unique target recovery.
"""
from __future__ import annotations

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import signal
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from diagnostic import diagnose
from model import CausalDiagram


def run_once(count, repeat, timeout):
    nodes = tuple(f"N{i}" for i in range(10))
    edges = tuple(zip(nodes[:-1], nodes[1:]))
    candidates = edges[:count]
    graph = CausalDiagram(nodes, directed_edges=edges, bidirected_edges=[])
    observed = frozenset((nodes[0], nodes[-1]))
    expected = {frozenset(s) for k in range(1, count + 1)
                for s in combinations(candidates, k)}
    queries = 0
    visited = 0

    def oracle(a, b, conditioning):
        nonlocal queries
        assert {a, b} == observed and not conditioning
        queries += 1
        return True

    def feasible(subset):
        nonlocal visited
        visited += 1
        return True

    def alarm(*args):
        raise TimeoutError("per-run wall-clock cap")

    previous = signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    started = time.perf_counter()
    try:
        answer = diagnose(graph, observed, candidates, oracle, feasible)
        elapsed = time.perf_counter() - started
        assert len(answer["robust"]) == 0
        assert set(answer["non_robust"]) == set(candidates)
        assert set(answer["K"]) == expected
        assert visited == 2 ** count
        assert answer["E_hat"] is None
        status = "complete"
    except TimeoutError:
        elapsed = time.perf_counter() - started
        status = "timeout"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    return {"unresolved": count, "repeat": repeat, "seconds": elapsed,
            "status": status, "feasible_sets_visited": visited,
            "regime_oracle_calls": queries,
            "expected_compatible_sets": 2 ** count - 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=3.0)
    args = parser.parse_args()
    if not 0 < args.timeout <= 10:
        parser.error("timeout must be positive and at most ten seconds")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = [run_once(u, repeat, args.timeout)
            for u in (2, 4, 6, 8) for repeat in range(3)]
    with (args.out_dir / "unresolved_runtime.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader(); writer.writerows(rows)
    summary = {"nodes": 10, "observed_nodes": 2, "repeats": 3,
               "timeout_seconds": args.timeout, "oracle": "cut-chain endpoint independence",
               "independent_reference": "all nonempty candidate subsets",
               "scope": "exact-C1 enumeration cost under ambiguity, not a recovery-rate benchmark",
               "results": []}
    for u in (2, 4, 6, 8):
        group = [r for r in rows if r["unresolved"] == u]
        completed = [r["seconds"] for r in group if r["status"] == "complete"]
        summary["results"].append({"unresolved": u, "complete": len(completed),
            "median_complete_seconds": statistics.median(completed) if completed else None,
            "candidate_sets": 2 ** u})
    (args.out_dir / "unresolved_runtime.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
