"""
Counterfactual randomization (ctf-Rand) support for CCIL experiments.

This module adds *edge-level* intervention semantics to the causal-diagram
and SCM machinery in `model`.  It implements the L_{2.5} regime
operations needed by the paper:

  * `regime_graph(G, E_star)` -- the regime graph G^{E*} as defined in
    paper Sec.4 Def `def:regime-graph`.  For d-separation purposes, severing
    the modified edges is equivalent to formally adding injected-input
    nodes (which carry no probabilistic dependence).

  * `regime_underbar(G, E_star, X)` -- (G^{E*})_underline{X}, used by the
    regime-modified pi-backdoor admissibility check
    (paper `def:regime-backdoor`).

  * `query_ctf(scm, ...)` -- extension of `SCM.query00` that accepts a
    `ctf_intervention` dict {(H, C): h_value}.  Implements paper
    `def:ctf-rand`: for each evaluation of f_C, the parent value of H is
    locally replaced by h_value while H itself retains its natural value
    and any other child of H still sees the natural H.

  * `sample_ctf(scm, ...)` -- analogous extension of `SCM.sample`.

For the fixed edge-value mappings represented here, the paper's restricted
edge-regime class evaluates every mechanism once in one modified regime and
is conflict-free by construction. `certify_agent_feasible_regime` checks the
primitive-capability part of the sampling procedure (Select, edge-level
ctf-Rand, and Read of every requested observed variable), together with
caller-supplied certificates for joint availability and positive joint support.

Soft-intervention / policy-modified models are not implemented in this
module.
"""
from collections import defaultdict
from itertools import product
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Tuple, Union

import numpy as np

from model import CausalDiagram, StructuralCausalModel
from utils import with_default


# ----- ctf-intervention type --------------------------------------------------
#
# A ctf-intervention is a mapping  (H, C) -> h_value
# where (H, C) is a directed edge (H is a parent, C is the receiving child)
# and h_value is the injected parent value seen by f_C.
#
# We accept either a dict or an iterable of (H, C, h_value) triples.
CtfDict = Mapping[Tuple[str, str], Any]
CtfArg = Union[CtfDict, Iterable[Tuple[str, str, Any]]]
SelectAvailability = Callable[[], bool]
CtfRandAvailability = Callable[[Tuple[str, str]], bool]
ReadAvailability = Callable[[str], bool]
ConflictFreeCertificate = Callable[[Mapping[Tuple[str, str], Any]], bool]


def _normalize_ctf(ctf_intervention: Optional[CtfArg]) -> Dict[Tuple[str, str], Any]:
    """Turn flexible inputs into a canonical {(H, C): h_value} dict."""
    if ctf_intervention is None:
        return {}
    if isinstance(ctf_intervention, Mapping):
        out = {}
        for key, val in ctf_intervention.items():
            if not (isinstance(key, tuple) and len(key) == 2):
                raise ValueError(
                    f"ctf_intervention keys must be (parent, child) pairs; got {key!r}")
            out[(key[0], key[1])] = val
        return out
    out = {}
    for item in ctf_intervention:
        if not (isinstance(item, tuple) and len(item) == 3):
            raise ValueError(
                "ctf_intervention as iterable must contain (parent, child, value) triples; "
                f"got {item!r}")
        h, c, v = item
        out[(h, c)] = v
    return out


def validate_ctf_intervention(G: CausalDiagram, ctf_intervention: CtfArg) -> Dict[Tuple[str, str], Any]:
    """Check that every (H, C) in `ctf_intervention` is a directed edge of G.

    Returns the canonicalized dict. Raises ValueError on unknown edges.
    A mapping assigns one fixed input to each receiving child mechanism, so
    it is conflict-free within the paper's constant edge-regime class.
    """
    canon = _normalize_ctf(ctf_intervention)
    for (h, c), _ in canon.items():
        if not G.has_edge(h, c):
            raise ValueError(
                f"ctf_intervention edge ({h}->{c}) is not a directed edge of the diagram.")
    return canon


def certify_agent_feasible_regime(
    G: CausalDiagram,
    ctf_intervention: CtfArg,
    *,
    observed_variables: Iterable[str],
    select_available: SelectAvailability,
    ctf_rand_available: CtfRandAvailability,
    read_available: ReadAvailability,
    conflict_free: Optional[ConflictFreeCertificate] = None,
    jointly_available: Optional[ConflictFreeCertificate] = None,
    joint_support: Optional[ConflictFreeCertificate] = None,
) -> Dict[Tuple[str, str], Any]:
    """Validate a concrete realization of a fixed edge-value regime.

    The routine validates graph membership, selection availability, every
    required edge-level ctf-Rand operation, and reads of the requested
    observed variables. A fixed mapping evaluates each child mechanism once
    in a single modified regime, so it is conflict-free by construction.
    Nonempty assignments require a certificate that the required operations
    can be used jointly and that their joint randomizer law assigns the
    requested tuple positive probability. Independent full-support laboratory
    devices may declare these conditions directly.
    """
    canon = validate_ctf_intervention(G, ctf_intervention)
    observed = tuple(sorted(set(observed_variables)))
    unknown_observed = [variable for variable in observed if variable not in G.V]
    if unknown_observed:
        raise ValueError(
            "Observed variables are not in the causal diagram: "
            f"{unknown_observed}"
        )
    if not select_available():
        raise ValueError("Agent lacks the required Select operation")
    unavailable = [
        edge for edge in sorted(canon)
        if not ctf_rand_available(edge)
    ]
    if unavailable:
        raise ValueError(
            "Agent lacks required ctf-Rand actions: "
            f"{unavailable}"
        )
    unreadable = [variable for variable in observed if not read_available(variable)]
    if unreadable:
        raise ValueError(
            "Agent lacks required Read operations: "
            f"{unreadable}"
        )
    if conflict_free is not None and not conflict_free(canon):
        raise ValueError(
            "Counterfactual edge regime lacks a conflict-free certificate"
        )
    if canon and (jointly_available is None or not jointly_available(canon)):
        raise ValueError("Joint use of the requested operations has not been certified")
    if canon and (joint_support is None or not joint_support(canon)):
        raise ValueError("Positive joint support for the requested assignment has not been certified")
    return canon


# ----- graph-level utilities --------------------------------------------------

def regime_graph(G: CausalDiagram, E_star: Iterable[Tuple[str, str]]) -> CausalDiagram:
    """The regime graph G^{E*} obtained by removing each modified edge.

    For d-separation purposes this equals the formal definition (which
    replaces (A_i -> B_i) by an injected-input edge a'_i -> B_i): the
    injected nodes a'_i have no incoming edges and a single outgoing edge
    each, contributing nothing to any d-connection between original
    variables.

    Parameters
    ----------
    G : CausalDiagram
        The natural causal diagram.
    E_star : iterable of (A_i, B_i) pairs
        The directed edges modified by the L_{2.5} expert.
    """
    edges = list(E_star)
    if not edges:
        return G
    edges = [tuple(e) for e in edges]
    for e in edges:
        if len(e) != 2 or not G.has_edge(*e):
            raise ValueError(f"E_star contains an invalid or non-existent directed edge: {e!r}")
    return G - edges


def regime_underbar(G: CausalDiagram, E_star: Iterable[Tuple[str, str]], X: str) -> CausalDiagram:
    """Return (G^{E*})_underline{X}: regime graph with X's outgoing edges further removed.

    This is the graph used by the regime-modified pi-backdoor criterion
    (paper `def:regime-backdoor`).
    """
    return regime_graph(G, E_star).underbar(X)


# ----- SCM-level evaluation ---------------------------------------------------

def _eval_with_local_view(F_V_i, assigned: Dict[str, Any], overrides: Dict[str, Any]) -> Any:
    """Call a single mechanism f_{V_i}(parents) with selected parents overridden.

    A *local copy* of the global `assigned` dict is patched with `overrides`
    before being passed to f_{V_i}; the global `assigned` is NOT modified, so
    other variables (including other children of an overridden parent) still
    see the natural parent values when their own mechanisms run.
    """
    if not overrides:
        return F_V_i(assigned)
    local = dict(assigned)
    for h, h_inj in overrides.items():
        local[h] = h_inj
    return F_V_i(local)


def query_ctf(scm: StructuralCausalModel,
              outcome: Union[str, Tuple[str, ...]],
              condition: Optional[Mapping[str, Any]] = None,
              intervention: Optional[Mapping[str, Any]] = None,
              ctf_intervention: Optional[CtfArg] = None,
              verbose: bool = False) -> Dict[Tuple[Any, ...], float]:
    """Extension of `SCM.query` that accepts edge-level ctf-Rand interventions.

    `intervention` is the standard hard-do (variable-level) parameter accepted
    by `SCM.query`.  `ctf_intervention` adds edge-level overrides per
    paper `def:ctf-rand`.

    The two intervention types may be combined (different variables / edges).
    """
    if isinstance(outcome, str):
        outcome = (outcome,)
    condition = dict(with_default(condition, {}))
    intervention = dict(with_default(intervention, {}))
    ctf = validate_ctf_intervention(scm.G, ctf_intervention)

    if not outcome:
        for cv, cval in condition.items():
            if cv in intervention and cval != intervention[cv]:
                return defaultdict(lambda: 0.)
        return {(): 1.}

    # Pre-bucket ctf-overrides by receiving child for fast lookup.
    overrides_for_child: Dict[str, Dict[str, Any]] = defaultdict(dict)
    for (h, c), h_inj in ctf.items():
        overrides_for_child[c][h] = h_inj

    U_list = list(sorted(scm.G.U | scm.more_U))
    D = scm.D
    P_U = scm.P_U
    V_ordered = scm.G.causal_order()
    if verbose:
        print(f"ORDER: {V_ordered}")

    prob_outcome: Dict[Tuple[Any, ...], float] = defaultdict(lambda: 0.)
    normalizer = 0.0

    for u in product(*[D[U_i] for U_i in U_list]):
        assigned = dict(zip(U_list, u))
        p_u = P_U(assigned) if P_U else 1.
        if p_u == 0:
            continue

        for V_i in V_ordered:
            if V_i in intervention:
                assigned[V_i] = intervention[V_i]
            else:
                assigned[V_i] = _eval_with_local_view(
                    scm.F[V_i], assigned, overrides_for_child.get(V_i, {}))

        if not all(assigned[V_i] == condition[V_i] for V_i in condition):
            continue
        normalizer += p_u
        prob_outcome[tuple(assigned[V_i] for V_i in outcome)] += p_u

    if not prob_outcome or normalizer == 0:
        return defaultdict(lambda: float("nan"))
    return defaultdict(lambda: 0., {k: v / normalizer for k, v in prob_outcome.items()})


def sample_ctf(scm: StructuralCausalModel,
               size: int,
               intervention: Optional[Mapping[str, Any]] = None,
               ctf_intervention: Optional[CtfArg] = None,
               user_order: Optional[Iterable[str]] = None,
               rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Extension of `SCM.sample` that accepts edge-level ctf-Rand interventions.

    Returns an ndarray of shape (size, |V_ordered|).  Variable order is
    `user_order` if provided, otherwise the SCM's causal order.
    """
    intervention = dict(with_default(intervention, {}))
    ctf = validate_ctf_intervention(scm.G, ctf_intervention)
    overrides_for_child: Dict[str, Dict[str, Any]] = defaultdict(dict)
    for (h, c), h_inj in ctf.items():
        overrides_for_child[c][h] = h_inj

    if rng is None:
        rng = np.random.default_rng()

    U_list = list(sorted(scm.G.U | scm.more_U))
    D = scm.D
    P_U = scm.P_U
    eval_order = scm.G.causal_order()
    V_ordered = tuple(with_default(user_order, eval_order))

    u_vals = {tuple(u): P_U(dict(zip(U_list, u))) for u in product(*[D[U_i] for U_i in U_list])}
    u_configs = tuple(u_vals.keys())
    weights = np.array(list(u_vals.values()), dtype=float)
    weights = weights / weights.sum() if weights.sum() > 0 else weights
    unit_counts = rng.multinomial(size, weights)

    data = np.zeros((size, len(V_ordered)))
    offset = 0
    for ith_unit, how_many in enumerate(unit_counts):
        if how_many == 0:
            continue
        u = u_configs[ith_unit]
        assigned = dict(zip(U_list, u))
        for V_i in eval_order:
            if V_i in intervention:
                assigned[V_i] = intervention[V_i]
            else:
                assigned[V_i] = _eval_with_local_view(
                    scm.F[V_i], assigned, overrides_for_child.get(V_i, {}))
        generated = np.array([assigned[V_i] for V_i in V_ordered])
        data[offset:offset + how_many, :] = generated
        offset += how_many
    rng.shuffle(data)
    return data


# ----- convenience API for paper conventions ----------------------------------

def regime_pi_backdoor_admissible(G: CausalDiagram,
                                  E_star: Iterable[Tuple[str, str]],
                                  X: str,
                                  Y: str,
                                  Z: Iterable[str]) -> bool:
    """Decide whether Z is a regime-modified pi-backdoor admissible set
    for (X, Y) under the regime graph G^{E*}, per paper `def:regime-backdoor`.

    Tests Y _||_ X | Z in (G^{E*})_underline{X}.
    """
    return regime_underbar(G, E_star, X).independent({Y}, {X}, set(Z))


__all__ = [
    "regime_graph",
    "regime_underbar",
    "regime_pi_backdoor_admissible",
    "query_ctf",
    "sample_ctf",
    "validate_ctf_intervention",
    "certify_agent_feasible_regime",
]
