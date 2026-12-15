"""End-to-end C1 -> C2 -> C3 exact-regime recovery pipeline."""
from __future__ import annotations

from itertools import chain
from typing import Any, Callable, Dict, FrozenSet, Iterable, Mapping, Optional, Sequence, Tuple

from model import CausalDiagram
from diagnostic import (
    Edge,
    FeasibleEdgeSet,
    UnresolvedCIError,
    diagnose,
    oracle_from_distribution,
)
from regime_recovery import (
    RegimeFeasibility,
    UnsupportedNaturalRow,
    recover_edge_values_markovian,
    validate_distribution,
    validate_support,
)
from soft_policy import build_imitator_policy_from_distribution


ValueRecovery = Callable[[FrozenSet[Edge]], Dict[str, Any]]


def recover_exact_regime_and_policy(
    G: CausalDiagram,
    observed: Sequence[str],
    candidate_edges: Iterable[Edge],
    p_natural: Mapping[Tuple[Any, ...], float],
    p_regime: Mapping[Tuple[Any, ...], float],
    domains: Mapping[str, Tuple[Any, ...]],
    X: str,
    Y: str,
    value_recovery: ValueRecovery,
    *,
    candidate_Z: Optional[Iterable[str]] = None,
    feasible_edge_set: Optional[FeasibleEdgeSet] = None,
    feasible_regime: Optional[RegimeFeasibility] = None,
    expert_feasible_regime: Optional[RegimeFeasibility] = None,
    pre_action_readable: Optional[Iterable[str]] = None,
    can_replace_mechanism: Optional[bool] = None,
    ci_atol: float = 1e-10,
) -> Dict[str, Any]:
    """Run the three constructive stages without oracle regime inputs.

    Empty candidate sets, multiple candidates, and unassessable C2 rows
    have distinct outcomes. A custom C2 scorer should return the complete
    list in ``compatible_values`` and any unknowns in ``unsupported_values``.
    Each assignment covers the recovered edges and uses the declared source
    domains.
    A legacy scorer reporting only a singleton can still certify that value.

    C1 reads conditional independence from ``p_regime`` at the absolute
    tolerance ``ci_atol`` and the relative tolerance of
    :func:`diagnostic.oracle_from_distribution`. If some statement cannot be
    decided at these tolerances, the routine returns ``c1_unresolved`` and
    runs no later stage. ``success`` therefore refers to these tolerances
    and to the tolerance of the C2 scorer, not to exact arithmetic.

    ``feasible_edge_set`` and ``feasible_regime`` are capability inputs,
    not quantities learned from the CI oracle. If ``feasible_edge_set`` is
    omitted, the routine analyzes the declared universe consisting of all
    candidate subsets. If ``feasible_regime`` is omitted, it stops after C2
    with ``imitator_feasibility_unchecked`` rather than reporting end-to-end
    success without checking C2's imitator-feasibility clause.
    ``expert_feasible_regime`` restricts assignments before uniqueness.
    Without it, the unrestricted domain is an outer set under unknown
    expert constraints. Physical deployment additionally needs the policy
    mechanism and a declared set of variables readable before acting.
    """
    order = tuple(observed)
    if X not in order:
        raise ValueError(
            "The exact-regime policy pipeline requires the decision "
            f"variable {X!r} to be observed"
        )
    if X not in G.V or Y not in G.V:
        raise ValueError("X and Y must both belong to the causal diagram")
    candidate_edges = tuple(tuple(edge) for edge in candidate_edges)
    policy_targeting = tuple(
        edge for edge in candidate_edges
        if len(edge) == 2 and edge[1] == X
    )
    if policy_targeting:
        raise ValueError(
            "Exact-regime composition requires regime edges and the policy "
            f"to target distinct mechanisms; edges into X are unsupported: "
            f"{policy_targeting}"
        )
    validate_support(validate_distribution(p_natural, order), order, domains)
    regime_oracle = oracle_from_distribution(
        p_regime,
        order,
        domains=domains,
        atol=ci_atol,
    )
    try:
        c1 = diagnose(
            G,
            order,
            candidate_edges,
            regime_oracle,
            feasible_edge_set=feasible_edge_set,
        )
    except UnresolvedCIError as error:
        return {"status": "c1_unresolved", "error": str(error),
                "c1": None, "c2": None, "policy": None, "Z": None}
    edge_hat = c1["E_hat"]
    if edge_hat is None:
        return {
            "status": "c1_ambiguous" if c1["compatible_edge_sets"] else "c1_no_candidate",
            "c1": c1,
            "c2": None,
            "policy": None,
            "Z": None,
        }

    try:
        c2 = dict(value_recovery(edge_hat))
    except UnsupportedNaturalRow as error:
        return {"status": "c2_unsupported", "error": str(error), "edge_hat": edge_hat,
                "c1": c1, "c2": None, "policy": None, "Z": None}
    known = c2.get("compatible_values")
    if known is None and c2.get("value_hat") is not None:
        known = [c2["value_hat"]]
    unknown = c2.get("unsupported_values") or []
    for assignment in chain(known or (), unknown):
        if not isinstance(assignment, Mapping):
            raise ValueError("Each C2 assignment must be an edge-indexed mapping")
        if frozenset(assignment) != edge_hat:
            raise ValueError("Each C2 assignment must cover exactly the recovered edges")
        for (source, _), value in assignment.items():
            if source not in domains:
                raise ValueError(f"No domain declared for C2 source variable {source}")
            if value not in domains[source]:
                raise ValueError(f"C2 value {value!r} is outside the domain of {source}")
    if known is not None:
        if expert_feasible_regime is not None:
            known = [v for v in known if expert_feasible_regime(edge_hat, v)]
            unknown = [v for v in unknown if expert_feasible_regime(edge_hat, v)]
            c2["expert_feasibility_checked"] = True
        c2.update(compatible_values=known, unsupported_values=unknown,
                  value_hat=known[0] if len(known) == 1 and not unknown else None)
    value_hat = c2.get("value_hat")
    if value_hat is None or c2.get("unsupported_values"):
        if c2.get("unsupported_values"):
            status = "c2_unsupported"
        elif "compatible_values" not in c2:
            status = "c2_unresolved"
        else:
            status = "c2_ambiguous" if c2["compatible_values"] else "c2_no_candidate"
        return {
            "status": status,
            "c1": c1,
            "c2": c2,
            "edge_hat": edge_hat,
            "policy": None,
            "Z": None,
        }

    if feasible_regime is None:
        return {
            "status": "imitator_feasibility_unchecked",
            "c1": c1,
            "c2": c2,
            "edge_hat": edge_hat,
            "value_hat": value_hat,
            "policy": None,
            "Z": None,
        }

    if not feasible_regime(edge_hat, value_hat):
        return {
            "status": "imitator_infeasible",
            "c1": c1,
            "c2": c2,
            "edge_hat": edge_hat,
            "value_hat": value_hat,
            "policy": None,
            "Z": None,
        }

    if can_replace_mechanism is False:
        return {"status": "policy_mechanism_unavailable", "c1": c1, "c2": c2,
                "edge_hat": edge_hat, "value_hat": value_hat, "policy": None, "Z": None}
    if can_replace_mechanism is None or pre_action_readable is None:
        return {"status": "policy_capabilities_unchecked", "c1": c1, "c2": c2,
                "edge_hat": edge_hat, "value_hat": value_hat, "policy": None, "Z": None}
    try:
        policy, Z = build_imitator_policy_from_distribution(
            G,
            edge_hat,
            p_regime,
            order,
            domains,
            X,
            Y,
            candidate_Z=candidate_Z,
            pre_action_readable=pre_action_readable,
        )
    except ValueError as error:
        return {
            "status": "c3_failure",
            "c1": c1,
            "c2": c2,
            "edge_hat": edge_hat,
            "value_hat": value_hat,
            "policy": None,
            "Z": None,
            "error": str(error),
        }

    return {
        "status": "success",
        "c1": c1,
        "c2": c2,
        "edge_hat": edge_hat,
        "value_hat": value_hat,
        "policy": policy,
        "Z": Z,
    }


def recover_markovian_exact_regime_and_policy(
    G: CausalDiagram,
    observed: Sequence[str],
    candidate_edges: Iterable[Edge],
    p_natural: Mapping[Tuple[Any, ...], float],
    p_regime: Mapping[Tuple[Any, ...], float],
    domains: Mapping[str, Tuple[Any, ...]],
    X: str,
    Y: str,
    *,
    candidate_Z: Optional[Iterable[str]] = None,
    feasible_edge_set: Optional[FeasibleEdgeSet] = None,
    feasible_regime: Optional[RegimeFeasibility] = None,
    expert_feasible_regime: Optional[RegimeFeasibility] = None,
    pre_action_readable: Optional[Iterable[str]] = None,
    can_replace_mechanism: Optional[bool] = None,
    distribution_tolerance: float = 1e-8,
    ci_atol: float = 1e-10,
) -> Dict[str, Any]:
    """Convenience pipeline using full-joint edge g-formula value recovery."""

    def recover_values(edge_set: FrozenSet[Edge]) -> Dict[str, Any]:
        return recover_edge_values_markovian(
            G,
            edge_set,
            p_natural,
            p_regime,
            observed,
            domains,
            tolerance=distribution_tolerance,
            expert_feasible_regime=expert_feasible_regime,
        )

    return recover_exact_regime_and_policy(
        G,
        observed,
        candidate_edges,
        p_natural,
        p_regime,
        domains,
        X,
        Y,
        recover_values,
        candidate_Z=candidate_Z,
        feasible_edge_set=feasible_edge_set,
        feasible_regime=feasible_regime,
        pre_action_readable=pre_action_readable,
        can_replace_mechanism=can_replace_mechanism,
        ci_atol=ci_atol,
    )


__all__ = [
    "recover_exact_regime_and_policy",
    "recover_markovian_exact_regime_and_policy",
]
