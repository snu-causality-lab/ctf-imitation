"""Graph-sharp partial identification for the binary NDE bow example.

Graph fragment
--------------
``X -> W``, ``X <-> W``, ``X -> T``, ``W -> T``.

The expert may inject ``a_T`` on ``X -> T`` and ``a_W`` on ``X -> W``.
The resulting target is ``T_{a_T, W_{a_W}}``.  The bow component and the
unconfounded T mechanism must be handled separately:

* ``(X, W_0, W_1)`` is one eight-state response type for the bow
  c-component.  The full observed ``P(X,W)`` supplies its constraints.
* ``P(T=1 | X=a_T, W=w)`` is identified from the separate T component.

This is not the old unrestricted simplex over
``(W_a, T_{x,0}, T_{x,1})``.  That construction correlates distinct
c-components and is generally only an outer relaxation.
"""
from __future__ import annotations

from itertools import product
from math import isfinite
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog

from regime_recovery import validate_distribution


Distribution = Mapping[Tuple[Any, ...], float]


def _bow_states() -> np.ndarray:
    """Rows ``(X, W_0, W_1)`` in lexicographic order."""
    return np.asarray(list(product((0, 1), repeat=3)), dtype=int)


def _coerce_p_xw(p_xw: Mapping[Tuple[int, int], float]) -> Dict[Tuple[int, int], float]:
    out = {(x, w): float(p_xw.get((x, w), 0.0)) for x, w in product((0, 1), repeat=2)}
    if any(not isfinite(float(mass)) for mass in p_xw.values()):
        raise ValueError("P(X,W) contains a non-finite mass")
    if any(float(mass) != 0.0 and tuple(key) not in out for key, mass in p_xw.items()):
        raise ValueError("P(X,W) has mass outside the binary domain")
    if any(v < -1e-12 for v in out.values()):
        raise ValueError("P(X,W) contains negative mass")
    total = sum(out.values())
    if abs(total - 1.0) > 1e-8:
        raise ValueError(f"P(X,W) sums to {total}, not 1")
    return out


def bow_bounds_8state(
    p_xw: Mapping[Tuple[int, int], float],
    a: int,
) -> Tuple[float, float]:
    """Sharp bounds on ``q_a = P(W_a=1)`` for the binary bow graph.

    The LP variable is ``phi[x,w0,w1] = P(X=x,W_0=w0,W_1=w1)``.
    Observational consistency imposes

    ``P(X=x,W=w) = sum 1{W_x=w} phi[x,w0,w1]``.

    Every feasible point defines a canonical bow SCM, so both extrema are
    attainable and graph-sharp.
    """
    if a not in (0, 1):
        raise ValueError("a must be binary")
    observed = _coerce_p_xw(p_xw)
    states = _bow_states()

    A_eq: List[np.ndarray] = []
    b_eq: List[float] = []
    for x, w in product((0, 1), repeat=2):
        realized_w = states[:, 1] if x == 0 else states[:, 2]
        A_eq.append(((states[:, 0] == x) & (realized_w == w)).astype(float))
        b_eq.append(observed[(x, w)])

    objective = states[:, 1 + a].astype(float)
    bounds = [(0.0, None)] * len(states)

    lower = linprog(
        objective,
        A_eq=np.asarray(A_eq),
        b_eq=np.asarray(b_eq),
        bounds=bounds,
        method="highs",
    )
    upper = linprog(
        -objective,
        A_eq=np.asarray(A_eq),
        b_eq=np.asarray(b_eq),
        bounds=bounds,
        method="highs",
    )
    if not lower.success or not upper.success:
        raise ValueError(
            "Bow LP failed: "
            f"lower={lower.message!r}, upper={upper.message!r}"
        )
    return float(lower.fun), float(-upper.fun)


def bow_bounds_closed_form(
    p_xw: Mapping[Tuple[int, int], float],
    a: int,
) -> Tuple[float, float]:
    """Closed-form check of :func:`bow_bounds_8state`.

    ``W_a`` is observed among units with ``X=a`` and unrestricted among the
    remaining units.
    """
    observed = _coerce_p_xw(p_xw)
    lower = observed[(a, 1)]
    upper = lower + observed[(1 - a, 0)] + observed[(1 - a, 1)]
    return float(lower), float(upper)


def bow_joint_feasible_8state(
    p_natural_xw: Mapping[Tuple[int, int], float],
    p_regime_xw: Mapping[Tuple[int, int], float],
    a: int,
) -> bool:
    """Check joint natural/regime feasibility for one bow-edge value.

    A single response-type distribution
    ``phi[x,w0,w1] = P(X=x,W_0=w0,W_1=w1)`` must reproduce both

    * the natural law ``P^nat(X=x,W=W_x)``, and
    * the regime law ``P^reg(X=x,W=W_a)``.

    This uses the observed ``X`` coordinate in the regime distribution.
    Marginal overlap of ``P^reg(W)`` with the ordinary bow bounds is only a
    weaker, restricted-signature condition.
    """
    if a not in (0, 1):
        raise ValueError("a must be binary")
    natural = _coerce_p_xw(p_natural_xw)
    regime = _coerce_p_xw(p_regime_xw)
    states = _bow_states()

    A_eq: List[np.ndarray] = []
    b_eq: List[float] = []
    for x, w in product((0, 1), repeat=2):
        natural_w = states[:, 1] if x == 0 else states[:, 2]
        A_eq.append(
            ((states[:, 0] == x) & (natural_w == w)).astype(float)
        )
        b_eq.append(natural[(x, w)])

    regime_w = states[:, 1 + a]
    for x, w in product((0, 1), repeat=2):
        A_eq.append(
            ((states[:, 0] == x) & (regime_w == w)).astype(float)
        )
        b_eq.append(regime[(x, w)])

    result = linprog(
        np.zeros(len(states), dtype=float),
        A_eq=np.asarray(A_eq),
        b_eq=np.asarray(b_eq),
        bounds=[(0.0, None)] * len(states),
        method="highs",
    )
    return bool(result.success)


def nde_t_bounds(
    p_xw: Mapping[Tuple[int, int], float],
    p_t1_given_xw: Mapping[Tuple[int, int], float],
    a_T: int,
    a_W: int,
) -> Tuple[float, float]:
    """Sharp bounds on ``P(T_{a_T,W_{a_W}}=1)``.

    The affine map is

    ``c_0 + (c_1-c_0) q_{a_W}``,

    where ``c_w=P(T=1|X=a_T,W=w)``.
    """
    if a_T not in (0, 1) or a_W not in (0, 1):
        raise ValueError("a_T and a_W must be binary")
    q_lo, q_hi = bow_bounds_8state(p_xw, a_W)
    c0 = float(p_t1_given_xw[(a_T, 0)])
    c1 = float(p_t1_given_xw[(a_T, 1)])
    endpoints = (c0 + (c1 - c0) * q_lo, c0 + (c1 - c0) * q_hi)
    return min(endpoints), max(endpoints)


def marginal(
    distribution: Distribution,
    var_order: Sequence[str],
    target_order: Sequence[str],
) -> Dict[Tuple[Any, ...], float]:
    """Marginalize a finite joint distribution."""
    order = tuple(var_order)
    target = tuple(target_order)
    indices = tuple(order.index(v) for v in target)
    out: Dict[Tuple[Any, ...], float] = {}
    for row, mass in distribution.items():
        key = tuple(row[i] for i in indices)
        out[key] = out.get(key, 0.0) + float(mass)
    return out


def _validate_binary_joint(
    distribution: Distribution,
    var_order: Sequence[str],
    variables: Sequence[str],
) -> None:
    """Check binary support before the bow signature drops any coordinates."""
    order = tuple(var_order)
    indices = tuple(order.index(variable) for variable in variables)
    law = validate_distribution(distribution, order)
    for row, mass in law.items():
        if mass > 0 and any(row[i] not in (0, 1) for i in indices):
            raise ValueError("P(X,W,T) has positive mass outside the binary domains")


def conditional_t1_given_xw(
    p_natural: Distribution,
    var_order: Sequence[str],
    *,
    X: str = "X",
    W: str = "W",
    T: str = "T",
    positivity_tol: float = 1e-12,
) -> Dict[Tuple[int, int], float]:
    """Extract ``P(T=1|X=x,W=w)`` from the natural observed joint."""
    _validate_binary_joint(p_natural, var_order, (X, W, T))
    p_xwt = marginal(p_natural, var_order, (X, W, T))
    out: Dict[Tuple[int, int], float] = {}
    for x, w in product((0, 1), repeat=2):
        denominator = p_xwt.get((x, w, 0), 0.0) + p_xwt.get((x, w, 1), 0.0)
        if denominator <= positivity_tol:
            raise ValueError(f"Positivity fails at X={x}, W={w}")
        out[(x, w)] = p_xwt.get((x, w, 1), 0.0) / denominator
    return out


def _max_abs_distance(
    left: Mapping[Tuple[Any, ...], float],
    right: Mapping[Tuple[Any, ...], float],
) -> float:
    keys = set(left) | set(right)
    return max((abs(float(left.get(k, 0.0)) - float(right.get(k, 0.0))) for k in keys), default=0.0)


def signature_compatible_edge_values_nde_bow(
    p_natural: Distribution,
    p_regime: Distribution,
    var_order: Sequence[str],
    *,
    a_T_candidates: Iterable[int] = (0, 1),
    a_W_candidates: Iterable[int] = (0, 1),
    X: str = "X",
    W: str = "W",
    T: str = "T",
    tol: float = 1e-8,
) -> List[Dict[str, Any]]:
    """Restricted ``(W,T)`` signature set for edge-indexed values.

    A candidate ``(a_T,a_W)`` is retained exactly when

    1. the observed regime value ``P^regime(W=1)`` lies in the graph-sharp
       interval for ``P(W_{a_W}=1)``, and
    2. the observed regime ``P(W,T)`` equals
       ``P^regime(W=w) P(T=t|X=a_T,W=w)``.

    Condition 2 uses the same observed ``P^regime(W)`` as condition 1, so
    this is a joint feasibility check for the displayed signature, not
    separate interval overlap. It does *not* use ``P^regime(X,W)`` and is
    therefore an outer candidate set for full-data C2.
    """
    _validate_binary_joint(p_regime, var_order, (X, W, T))
    t_kernel = conditional_t1_given_xw(p_natural, var_order, X=X, W=W, T=T)
    p_xw = marginal(p_natural, var_order, (X, W))
    p_reg_wt = marginal(p_regime, var_order, (W, T))
    p_reg_w = marginal(p_regime, var_order, (W,))
    q_observed = float(p_reg_w.get((1,), 0.0))

    results: List[Dict[str, Any]] = []
    for a_T, a_W in product(tuple(a_T_candidates), tuple(a_W_candidates)):
        q_bounds = bow_bounds_8state(p_xw, a_W)
        q_compatible = q_bounds[0] - tol <= q_observed <= q_bounds[1] + tol

        predicted_wt: Dict[Tuple[int, int], float] = {}
        for w, t in product((0, 1), repeat=2):
            p_w = q_observed if w == 1 else 1.0 - q_observed
            p_t1 = t_kernel[(a_T, w)]
            predicted_wt[(w, t)] = p_w * (p_t1 if t == 1 else 1.0 - p_t1)
        distance = _max_abs_distance(predicted_wt, p_reg_wt)
        joint_compatible = q_compatible and distance <= tol
        t_bounds = nde_t_bounds(p_xw, t_kernel, a_T, a_W)
        results.append({
            "a_T": a_T,
            "a_W": a_W,
            "q_observed": q_observed,
            "q_bounds": q_bounds,
            "t_bounds": t_bounds,
            "wt_distance": distance,
            "compatible": joint_compatible,
        })
    return results


def identified_edge_values_nde_bow(
    p_natural: Distribution,
    p_regime: Distribution,
    var_order: Sequence[str],
    *,
    a_T_candidates: Iterable[int] = (0, 1),
    a_W_candidates: Iterable[int] = (0, 1),
    X: str = "X",
    W: str = "W",
    T: str = "T",
    tol: float = 1e-8,
) -> List[Dict[str, Any]]:
    """Compatibility certificate using the observed ``(X,W,T)`` signature.

    For ``a_W``, the eight-state bow LP must reproduce natural
    ``P(X,W_X)`` and regime ``P(X,W_{a_W})`` with the *same* response-type
    distribution. For ``a_T``, the observed regime ``P(X,W,T)`` must agree
    with

    ``P^regime(X,W) P^natural(T | X=a_T,W)``.

    A singleton returned set is therefore a sound value-recovery
    certificate from ``S={X,W,T}``. A non-singleton set remains a
    signature-based outer set and must not be called the intrinsic full-data
    C2 set without checking the remaining observed variables jointly.
    """
    _validate_binary_joint(p_regime, var_order, (X, W, T))
    t_kernel = conditional_t1_given_xw(p_natural, var_order, X=X, W=W, T=T)
    p_natural_xw = marginal(p_natural, var_order, (X, W))
    p_regime_xw = marginal(p_regime, var_order, (X, W))
    p_regime_xwt = marginal(p_regime, var_order, (X, W, T))
    p_regime_w = marginal(p_regime, var_order, (W,))
    q_observed = float(p_regime_w.get((1,), 0.0))

    results: List[Dict[str, Any]] = []
    for a_T, a_W in product(tuple(a_T_candidates), tuple(a_W_candidates)):
        bow_feasible = bow_joint_feasible_8state(
            p_natural_xw,
            p_regime_xw,
            a_W,
        )
        predicted_xwt: Dict[Tuple[int, int, int], float] = {}
        for x, w, t in product((0, 1), repeat=3):
            p_xw = float(p_regime_xw.get((x, w), 0.0))
            p_t1 = t_kernel[(a_T, w)]
            predicted_xwt[(x, w, t)] = (
                p_xw * (p_t1 if t == 1 else 1.0 - p_t1)
            )
        distance = _max_abs_distance(predicted_xwt, p_regime_xwt)
        compatible = bow_feasible and distance <= tol
        results.append({
            "a_T": a_T,
            "a_W": a_W,
            "q_observed": q_observed,
            "q_bounds": bow_bounds_8state(p_natural_xw, a_W),
            "t_bounds": nde_t_bounds(
                p_natural_xw,
                t_kernel,
                a_T,
                a_W,
            ),
            "bow_joint_feasible": bow_feasible,
            "xwt_distance": distance,
            "compatible": compatible,
        })
    return results


def population_distributions_from_scm(
    scm,
    var_order: Sequence[str],
    expert_ctf_intervention: Mapping[Tuple[str, str], Any],
) -> Tuple[Dict[Tuple[Any, ...], float], Dict[Tuple[Any, ...], float]]:
    """Convenience adapter used only by synthetic experiments."""
    from ctf_intervention import query_ctf

    order = tuple(var_order)
    natural = dict(query_ctf(scm, order))
    regime = dict(query_ctf(scm, order, ctf_intervention=expert_ctf_intervention))
    return natural, regime


def identified_set_nde_bow_arc(
    scm,
    expert_ctf_intervention: Mapping[Tuple[str, str], Any],
    a_candidates: Iterable[Any],
    *,
    X_var: str = "X",
    W_var: str = "W",
    T_var: str = "T",
    observed_order: Optional[Sequence[str]] = None,
    tol: float = 1e-8,
) -> List[Dict[str, Any]]:
    """SCM adapter for the corrected two-edge NDE example.

    The computation itself consumes only the two observed population
    distributions.  The SCM is used here solely to generate synthetic data.
    """
    expected = {(X_var, T_var), (X_var, W_var)}
    if set(expert_ctf_intervention) != expected:
        raise ValueError(f"Expected modified edges {expected}, got {set(expert_ctf_intervention)}")
    order = tuple(observed_order or sorted(scm.G.V))
    natural, regime = population_distributions_from_scm(
        scm, order, expert_ctf_intervention
    )
    return identified_edge_values_nde_bow(
        natural,
        regime,
        order,
        a_T_candidates=a_candidates,
        a_W_candidates=a_candidates,
        X=X_var,
        W=W_var,
        T=T_var,
        tol=tol,
    )


__all__ = [
    "bow_bounds_8state",
    "bow_bounds_closed_form",
    "bow_joint_feasible_8state",
    "nde_t_bounds",
    "marginal",
    "conditional_t1_given_xw",
    "signature_compatible_edge_values_nde_bow",
    "identified_edge_values_nde_bow",
    "population_distributions_from_scm",
    "identified_set_nde_bow_arc",
]
