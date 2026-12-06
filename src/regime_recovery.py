"""Data-only recovery of edge-indexed values after C1 edge diagnosis.

The generic routine in this module covers fully observed Markovian DAGs.
For each candidate edge-value assignment it evaluates the edge g-formula
from the natural joint distribution and compares the resulting *full*
regime joint with the observed regime joint.

Confounded examples require a graph-specific identification or
partial-identification routine; the NDE bow implementation lives in
``partial_id_nde``.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import product
from math import isfinite
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

from model import CausalDiagram


Edge = Tuple[str, str]
Distribution = Mapping[Tuple[Any, ...], float]
RegimeFeasibility = Callable[[FrozenSet[Edge], Mapping[Edge, Any]], bool]


class UnsupportedNaturalRow(ValueError):
    """A candidate needs a natural conditional outside supported rows."""


def validate_distribution(
    distribution: Distribution,
    var_order: Sequence[str],
    *,
    tol: float = 1e-10,
) -> Dict[Tuple[Any, ...], float]:
    """Validate and normalize a finite population joint distribution."""
    order = tuple(var_order)
    out = {tuple(row): float(mass) for row, mass in distribution.items()}
    if any(len(row) != len(order) for row in out):
        raise ValueError("A distribution row does not match var_order")
    if any(not isfinite(mass) or mass < 0 for mass in out.values()):
        raise ValueError("distribution masses must be finite and nonnegative")
    total = sum(out.values())
    if abs(total - 1.0) > 1e-8:
        raise ValueError(f"distribution mass sums to {total}, not 1")
    if total <= 0:
        raise ValueError("distribution has zero total mass")
    return {row: mass / total for row, mass in out.items()}


def validate_support(
    distribution: Distribution,
    var_order: Sequence[str],
    domains: Mapping[str, Sequence[Any]],
) -> None:
    """Reject positive mass on a value outside its declared domain."""
    order = tuple(var_order)
    allowed = [tuple(domains[v]) for v in order]
    for row, mass in distribution.items():
        if mass > 0 and any(value not in values for value, values in zip(row, allowed)):
            raise ValueError(
                f"Row {tuple(row)!r} has positive mass outside the declared domains"
            )


def distribution_distance(
    left: Distribution,
    right: Distribution,
) -> Dict[str, float]:
    """Total variation and max-cell distance."""
    if any(not isfinite(mass) or mass < 0
           for law in (left, right) for mass in law.values()):
        raise ValueError("distribution masses must be finite and nonnegative")
    keys = set(left) | set(right)
    absolute = [
        abs(float(left.get(key, 0.0)) - float(right.get(key, 0.0)))
        for key in keys
    ]
    return {
        "tv": 0.5 * sum(absolute),
        "max_abs": max(absolute, default=0.0),
    }


def edge_g_formula_distribution(
    G: CausalDiagram,
    p_natural: Distribution,
    var_order: Sequence[str],
    domains: Mapping[str, Sequence[Any]],
    edge_values: Mapping[Edge, Any],
    *,
    positivity_tol: float = 1e-12,
) -> Dict[Tuple[Any, ...], float]:
    """Evaluate the edge g-formula for a fully observed Markovian DAG.

    For a child ``B``, every modified incoming edge ``A -> B`` replaces only
    the ``A`` coordinate passed to ``B``'s natural conditional.  The actual
    value of ``A`` remains unchanged for its other children.
    """
    order = tuple(var_order)
    if frozenset(order) != G.V:
        raise ValueError(
            "Generic edge g-formula requires every endogenous variable observed"
        )
    if G.U:
        raise ValueError(
            "Generic edge g-formula requires a Markovian DAG without bidirected edges"
        )
    natural = validate_distribution(p_natural, order)
    validate_support(natural, order, domains)
    index = {v: i for i, v in enumerate(order)}

    normalized_values = {tuple(edge): value for edge, value in edge_values.items()}
    for edge, value in normalized_values.items():
        if len(edge) != 2 or not G.has_edge(*edge):
            raise ValueError(f"Invalid modified edge: {edge}")
        if value not in domains[edge[0]]:
            raise ValueError(f"Value {value!r} is outside the domain of {edge[0]}")

    @lru_cache(maxsize=None)
    def conditional(
        variable: str,
        value: Any,
        parent_items: Tuple[Tuple[str, Any], ...],
    ) -> float:
        parent_values = dict(parent_items)
        numerator = 0.0
        denominator = 0.0
        for row, mass in natural.items():
            if all(row[index[p]] == v for p, v in parent_values.items()):
                denominator += mass
                if row[index[variable]] == value:
                    numerator += mass
        if denominator <= positivity_tol:
            raise UnsupportedNaturalRow(
                f"Positivity fails for {variable} at parents {parent_items}"
            )
        return numerator / denominator

    output: Dict[Tuple[Any, ...], float] = {}
    for row in product(*[tuple(domains[v]) for v in order]):
        assigned = dict(zip(order, row))
        mass = 1.0
        for variable in G.causal_order():
            parent_values = {p: assigned[p] for p in G.pa(variable)}
            for (source, child), injected in normalized_values.items():
                if child == variable:
                    parent_values[source] = injected
            mass *= conditional(
                variable,
                assigned[variable],
                tuple(sorted(parent_values.items())),
            )
            if mass == 0:
                break
        output[tuple(row)] = mass

    total = sum(output.values())
    if total <= 0:
        raise ValueError("Edge g-formula produced zero mass")
    return {row: mass / total for row, mass in output.items()}


def candidate_edge_value_assignments(
    edge_set: Iterable[Edge],
    domains: Mapping[str, Sequence[Any]],
) -> Iterable[Dict[Edge, Any]]:
    """Enumerate edge-indexed assignments, including distinct values per edge."""
    edges = tuple(sorted(tuple(edge) for edge in edge_set))
    for values in product(*[tuple(domains[source]) for source, _ in edges]):
        yield dict(zip(edges, values))


def recover_edge_values_markovian(
    G: CausalDiagram,
    edge_set: Iterable[Edge],
    p_natural: Distribution,
    p_regime: Distribution,
    var_order: Sequence[str],
    domains: Mapping[str, Sequence[Any]],
    *,
    tolerance: float = 1e-8,
    expert_feasible_regime: Optional[RegimeFeasibility] = None,
) -> Dict[str, Any]:
    """Match laws on expert-executable assignments, or on their domain outer set."""
    order = tuple(var_order)
    edges = frozenset(edge_set)
    validate_support(validate_distribution(p_natural, order), order, domains)
    observed_regime = validate_distribution(p_regime, order)
    validate_support(observed_regime, order, domains)
    candidates: List[Dict[str, Any]] = []
    compatible: List[Dict[Edge, Any]] = []
    unsupported = []
    for edge_values in candidate_edge_value_assignments(edges, domains):
        if expert_feasible_regime is not None and not expert_feasible_regime(edges, edge_values):
            continue
        try:
            predicted = edge_g_formula_distribution(G, p_natural, order, domains, edge_values)
        except UnsupportedNaturalRow as error:
            unsupported.append(edge_values)
            candidates.append({"edge_values": edge_values, "distance": None,
                               "compatible": None, "error": str(error)})
            continue
        distance = distribution_distance(predicted, observed_regime)
        is_compatible = distance["max_abs"] <= tolerance
        if is_compatible:
            compatible.append(edge_values)
        candidates.append({
            "edge_values": edge_values,
            "distance": distance,
            "compatible": is_compatible,
        })
    return {
        "compatible_values": compatible,
        "value_hat": compatible[0] if len(compatible) == 1 and not unsupported else None,
        "unsupported_values": unsupported,
        "expert_feasibility_checked": expert_feasible_regime is not None,
        "candidates": candidates,
    }


def population_distribution_from_scm(
    scm,
    var_order: Sequence[str],
    *,
    ctf_intervention: Optional[Mapping[Edge, Any]] = None,
) -> Dict[Tuple[Any, ...], float]:
    """Generate a synthetic population law; never used by the estimator."""
    from ctf_intervention import query_ctf

    return dict(
        query_ctf(
            scm,
            tuple(var_order),
            ctf_intervention=ctf_intervention,
        )
    )


__all__ = [
    "validate_distribution",
    "validate_support",
    "distribution_distance",
    "edge_g_formula_distribution",
    "candidate_edge_value_assignments",
    "recover_edge_values_markovian",
    "population_distribution_from_scm",
]
