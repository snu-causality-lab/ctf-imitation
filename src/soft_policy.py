"""
Soft-intervention (policy-modified mechanism) support for the imitator.

Combined with `ctf_intervention`, this module provides the full simulator for
the L_2.5 + L_2 imitator strategy of paper `prop:regime-imitating-policy`:

  imitator's strategy =
      (i) replicate the expert's ctf-Rand actions (E^*, a'_{E^*}), AND
      (ii) deploy a soft policy pi(X|Z) on the decision variable X,
          where Z is regime-modified pi-backdoor admissible and
          pi(X|Z) = P^{regime}(X|Z) (paper Eq. inside `prop:regime-imitating-policy`).

The soft policy replaces f_X with stochastic Bernoulli sampling from a CPT.
The CPT can be obtained either analytically from the expert's SCM (oracle,
zero estimation noise) or empirically from samples (Laplace-smoothed counts).

Soft-intervention here is in the sense of Pearl/Tian: f_X is wholly replaced
by a stochastic conditional that depends only on Z. Other mechanisms are
unchanged. This corresponds to paper `def:policy-modified-model`.

Hard interventions, edge-level ctf-Rand, and soft policies can be combined in
a single query/sample call; see `query_with_policy` and `sample_with_policy`.
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, product
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union

import numpy as np

from model import CausalDiagram, StructuralCausalModel
from utils import with_default
from ctf_intervention import (
    _eval_with_local_view,
    regime_graph,
    regime_underbar,
    validate_ctf_intervention,
)


# --- Policy data structure ----------------------------------------------------

@dataclass(frozen=True)
class Policy:
    """A soft policy pi(X | Z) represented as a CPT over Z value tuples.

    Attributes
    ----------
    X : str
        The decision variable replaced by this policy.
    Z : tuple of str
        Conditioning set (ordered).  Z values from the current sample are
        looked up in the CPT.
    cpt : dict {z_tuple: {x_value: prob}}
        Conditional probability table.  Each row sums to 1.
    """
    X: str
    Z: Tuple[str, ...]
    cpt: Dict[Tuple[Any, ...], Dict[Any, float]]

    def prob(self, x_value: Any, z_values: Tuple[Any, ...]) -> float:
        return float(self.cpt.get(z_values, {}).get(x_value, 0.0))

    def items(self, z_values: Tuple[Any, ...]) -> Iterable[Tuple[Any, float]]:
        return self.cpt.get(z_values, {}).items()

    def sample(self, z_values: Tuple[Any, ...], rng: np.random.Generator) -> Any:
        dist = self.cpt.get(z_values)
        if dist is None:
            raise KeyError(f"No CPT entry for z_values={z_values}")
        xs, probs = zip(*dist.items())
        probs_arr = np.array(probs, dtype=float)
        s = probs_arr.sum()
        if s == 0:
            raise ValueError(f"Zero-mass row in CPT at z_values={z_values}")
        probs_arr = probs_arr / s
        idx = int(rng.choice(len(xs), p=probs_arr))
        return xs[idx]


# --- Build CPT analytically from the SCM (oracle) -----------------------------

def cpt_from_scm(scm: StructuralCausalModel,
                 X: str,
                 Z: Iterable[str],
                 ctf_intervention=None,
                 hard_intervention: Optional[Mapping[str, Any]] = None,
                 ) -> Dict[Tuple[Any, ...], Dict[Any, float]]:
    """Compute P(X | Z) analytically from the SCM via oracle queries.

    `ctf_intervention` parameterises the regime under which the conditional is
    taken (e.g., the expert's E^*, a').  When the expert's regime is supplied,
    this returns P^{regime}(X | Z) -- exactly the imitating policy of
    `prop:regime-imitating-policy`.

    `hard_intervention` (optional) lets caller fix some variables to constants
    while computing P(X | Z, do(...)).
    """
    from ctf_intervention import query_ctf
    Z = tuple(Z)
    cpt: Dict[Tuple[Any, ...], Dict[Any, float]] = {}
    for z_tuple in product(*[scm.D[v] for v in Z]):
        condition = dict(zip(Z, z_tuple))
        p_x = query_ctf(scm, X, condition=condition,
                        intervention=hard_intervention,
                        ctf_intervention=ctf_intervention)
        # `query_ctf` returns a defaultdict keyed by (x,)
        row = {x_val: float(p_x[(x_val,)]) for x_val in scm.D[X]}
        # Skip unreachable z combinations (NaN row).
        s = sum(row.values())
        if np.isnan(s) or s == 0:
            row = {x_val: 1.0 / len(scm.D[X]) for x_val in scm.D[X]}
        else:
            row = {x_val: v / s for x_val, v in row.items()}
        cpt[z_tuple] = row
    return cpt


def cpt_from_data(data: np.ndarray,
                  var_order: Iterable[str],
                  X: str,
                  Z: Iterable[str],
                  domains: Mapping[str, Tuple[Any, ...]],
                  smoothing: float = 1e-4,
                  ) -> Dict[Tuple[Any, ...], Dict[Any, float]]:
    """Empirical CPT from sampled data with additive smoothing.

    Implements a per-row conditional probability table over arbitrary
    discrete domains.

    Parameters
    ----------
    data : ndarray of shape (n, |V|)
    var_order : iterable matching `data` columns
    X, Z : decision variable and conditioning set
    domains : {var: tuple of values}
    smoothing : per-cell additive smoothing (Laplace-style)
    """
    var_order = tuple(var_order)
    Z = tuple(Z)
    z_idx = [var_order.index(v) for v in Z]
    x_idx = var_order.index(X)
    cpt: Dict[Tuple[Any, ...], Dict[Any, float]] = {}
    for z_tuple in product(*[domains[v] for v in Z]):
        counts = {x_val: float(smoothing) for x_val in domains[X]}
        for row in data:
            if all(row[z_idx[i]] == z_tuple[i] for i in range(len(Z))):
                key = row[x_idx]
                # numpy may give numpy scalar, key by Python type when possible
                if isinstance(key, np.generic):
                    key = key.item()
                if key not in counts:
                    counts[key] = float(smoothing)
                counts[key] += 1.0
        total = sum(counts.values())
        cpt[z_tuple] = {x: c / total for x, c in counts.items()}
    return cpt


def cpt_from_distribution(
    distribution: Mapping[Tuple[Any, ...], float],
    var_order: Iterable[str],
    X: str,
    Z: Iterable[str],
    domains: Mapping[str, Tuple[Any, ...]],
    *,
    support_tol: float = 1e-12,
) -> Dict[Tuple[Any, ...], Dict[Any, float]]:
    """Compute ``P(X|Z)`` from an observed population regime joint.

    Exactly zero population context rows are completed uniformly. This does
    not infer population zero support from an unobserved sample context.
    Small positive rows at/below support_tol remain a numerical limitation.
    End-to-end experiments use this data-side constructor instead of
    :func:`cpt_from_scm`, which has oracle access to the hidden SCM.
    """
    order = tuple(var_order)
    Z = tuple(Z)
    if X not in order:
        raise ValueError(
            f"Decision variable {X!r} must be observed to construct P(X|Z)"
        )
    unobserved_context = sorted(set(Z) - set(order))
    if unobserved_context:
        raise ValueError(
            "Policy contexts must be observed; "
            f"missing={unobserved_context}"
        )
    indices = {v: order.index(v) for v in order}
    joint = {tuple(row): float(mass) for row, mass in distribution.items()}
    if support_tol < 0 or len(set(order)) != len(order) or X in Z:
        raise ValueError("Invalid support tolerance, variable order, or context")
    if any(not domains.get(v) for v in order):
        raise ValueError("Every observed variable needs a nonempty domain")
    for assignment, mass in joint.items():
        if (len(assignment) != len(order) or not np.isfinite(mass) or mass < 0
                or any(value not in domains[v] for v, value in zip(order, assignment))):
            raise ValueError("Invalid assignment or probability in regime joint")
    if not np.isclose(sum(joint.values()), 1.0, rtol=0, atol=1e-8):
        raise ValueError("Regime joint must have total probability one")
    cpt: Dict[Tuple[Any, ...], Dict[Any, float]] = {}
    for z_values in product(*[domains[v] for v in Z]):
        conditional = {x_value: 0.0 for x_value in domains[X]}
        for assignment, mass in joint.items():
            if all(
                assignment[indices[z]] == value
                for z, value in zip(Z, z_values)
            ):
                conditional[assignment[indices[X]]] += mass
        total = sum(conditional.values())
        if total == 0:
            cpt[z_values] = {x: 1.0 / len(domains[X]) for x in domains[X]}
            continue
        if total <= support_tol:
            raise ValueError(
                f"Policy context {dict(zip(Z, z_values))} has positive support below numerical tolerance"
            )
        cpt[z_values] = {
            x_value: mass / total
            for x_value, mass in conditional.items()
        }
    return cpt


# --- Combined evaluation: hard-do + ctf-Rand + soft policy --------------------

def _build_overrides(scm_G: CausalDiagram, ctf_intervention) -> Dict[str, Dict[str, Any]]:
    canon = validate_ctf_intervention(scm_G, ctf_intervention)
    out: Dict[str, Dict[str, Any]] = defaultdict(dict)
    for (h, c), h_inj in canon.items():
        out[c][h] = h_inj
    return out



def _policy_causal_order(G: CausalDiagram,
                         overrides_for_child: Mapping[str, Mapping[str, Any]],
                         policy_by_var: Mapping[str, Policy],
                         intervention: Mapping[str, Any]) -> List[str]:
    """Topological order of the policy/regime-modified evaluation graph.

    A policy variable depends on its context Z rather than on its natural
    parents, and an edge-overridden input is no longer a dependence of the
    receiving child.  A context that is a descendant of X in G but not in
    the modified graph (e.g. W once X->W is severed) is legitimate, so the
    evaluation order must follow the modified graph, not G.
    """
    deps: Dict[str, set] = {}
    for v in G.V:
        if v in intervention:
            deps[v] = set()
        elif v in policy_by_var:
            deps[v] = set(policy_by_var[v].Z)
        else:
            deps[v] = set(G.pa(v)) - set(overrides_for_child.get(v, {}))
    order: List[str] = []
    remaining = set(G.V)
    while remaining:
        ready = sorted(v for v in remaining if not (deps[v] & remaining))
        if not ready:
            raise ValueError(
                "cyclic dependence between policy contexts and mechanisms: "
                f"{sorted(remaining)}")
        order.extend(ready)
        remaining -= set(ready)
    return order


def query_with_policy(scm: StructuralCausalModel,
                      outcome: Union[str, Tuple[str, ...]],
                      condition: Optional[Mapping[str, Any]] = None,
                      intervention: Optional[Mapping[str, Any]] = None,
                      ctf_intervention=None,
                      policies: Optional[Iterable[Policy]] = None,
                      verbose: bool = False) -> Dict[Tuple[Any, ...], float]:
    """Analytic distribution P(outcome | condition, do(intervention), ctf-Rand, soft-policies).

    Marginalises over both exogenous U and policy stochasticity by branching the
    evaluation tree at each policy variable.
    """
    if isinstance(outcome, str):
        outcome = (outcome,)
    condition = dict(with_default(condition, {}))
    intervention = dict(with_default(intervention, {}))
    overrides_for_child = _build_overrides(scm.G, ctf_intervention)

    policies = list(with_default(policies, []))
    policy_by_var = {p.X: p for p in policies}
    for x in policy_by_var:
        if x in intervention:
            raise ValueError(f"Variable {x!r} is both hard-intervened and policy-controlled.")

    U_list = list(sorted(scm.G.U | scm.more_U))
    D = scm.D
    P_U = scm.P_U
    V_ordered = _policy_causal_order(scm.G, overrides_for_child,
                                     policy_by_var, intervention)
    if verbose:
        print(f"ORDER: {V_ordered}")

    prob_outcome: Dict[Tuple[Any, ...], float] = defaultdict(lambda: 0.0)
    normalizer = 0.0

    for u in product(*[D[U_i] for U_i in U_list]):
        u_assigned = dict(zip(U_list, u))
        p_u = P_U(u_assigned) if P_U else 1.0
        if p_u == 0.0:
            continue

        # Particle list: (assigned, weight); branches at policy variables.
        particles: List[Tuple[Dict[str, Any], float]] = [(u_assigned, p_u)]
        for V_i in V_ordered:
            new_particles: List[Tuple[Dict[str, Any], float]] = []
            for assigned, w in particles:
                if V_i in intervention:
                    new_a = dict(assigned)
                    new_a[V_i] = intervention[V_i]
                    new_particles.append((new_a, w))
                elif V_i in policy_by_var:
                    pol = policy_by_var[V_i]
                    z_tuple = tuple(assigned[z] for z in pol.Z)
                    items = list(pol.items(z_tuple))
                    if not items:
                        # No CPT row; treat as uniform over X domain
                        x_dom = D[V_i]
                        items = [(x, 1.0 / len(x_dom)) for x in x_dom]
                    for x_val, px in items:
                        if px == 0.0:
                            continue
                        new_a = dict(assigned)
                        new_a[V_i] = x_val
                        new_particles.append((new_a, w * px))
                else:
                    val = _eval_with_local_view(
                        scm.F[V_i], assigned, overrides_for_child.get(V_i, {}))
                    new_a = dict(assigned)
                    new_a[V_i] = val
                    new_particles.append((new_a, w))
            particles = new_particles

        for assigned, w in particles:
            if not all(assigned[V_i] == condition[V_i] for V_i in condition):
                continue
            normalizer += w
            prob_outcome[tuple(assigned[V_i] for V_i in outcome)] += w

    if not prob_outcome or normalizer == 0:
        return defaultdict(lambda: float('nan'))
    return defaultdict(lambda: 0.0,
                       {k: v / normalizer for k, v in prob_outcome.items()})


def sample_with_policy(scm: StructuralCausalModel,
                       size: int,
                       intervention: Optional[Mapping[str, Any]] = None,
                       ctf_intervention=None,
                       policies: Optional[Iterable[Policy]] = None,
                       user_order: Optional[Iterable[str]] = None,
                       rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Stochastic sample under combined hard / ctf-Rand / soft-policy interventions.

    Each row is generated independently because the policy is stochastic.
    """
    intervention = dict(with_default(intervention, {}))
    overrides_for_child = _build_overrides(scm.G, ctf_intervention)
    policies = list(with_default(policies, []))
    policy_by_var = {p.X: p for p in policies}
    for x in policy_by_var:
        if x in intervention:
            raise ValueError(f"Variable {x!r} is both hard-intervened and policy-controlled.")

    if rng is None:
        rng = np.random.default_rng()

    U_list = list(sorted(scm.G.U | scm.more_U))
    D = scm.D
    P_U = scm.P_U
    eval_order = _policy_causal_order(scm.G, overrides_for_child,
                                      policy_by_var, intervention)
    V_ordered = tuple(with_default(user_order, eval_order))

    u_vals = {tuple(u): P_U(dict(zip(U_list, u))) for u in product(*[D[U_i] for U_i in U_list])}
    weights = np.array(list(u_vals.values()), dtype=float)
    s = weights.sum()
    weights = weights / s if s > 0 else weights
    u_configs = tuple(u_vals.keys())
    unit_counts = rng.multinomial(size, weights)

    data = np.zeros((size, len(V_ordered)))
    offset = 0
    for ith_unit, how_many in enumerate(unit_counts):
        if how_many == 0:
            continue
        u = u_configs[ith_unit]
        # Per-replicate eval (policy is stochastic).
        for _ in range(how_many):
            assigned = dict(zip(U_list, u))
            for V_i in eval_order:
                if V_i in intervention:
                    assigned[V_i] = intervention[V_i]
                elif V_i in policy_by_var:
                    pol = policy_by_var[V_i]
                    z_tuple = tuple(assigned[z] for z in pol.Z)
                    assigned[V_i] = pol.sample(z_tuple, rng)
                else:
                    assigned[V_i] = _eval_with_local_view(
                        scm.F[V_i], assigned, overrides_for_child.get(V_i, {}))
            data[offset, :] = [assigned[V_i] for V_i in V_ordered]
            offset += 1
    rng.shuffle(data)
    return data


# --- Regime-modified pi-backdoor admissible set search ------------------------

def find_regime_pi_backdoor(G: CausalDiagram,
                            E_star: Iterable[Tuple[str, str]],
                            X: str, Y: str,
                            candidate_Z: Optional[Iterable[str]] = None,
                            observed: Optional[Iterable[str]] = None,
                            prefer_minimal: bool = True) -> Optional[frozenset]:
    """Search for a regime-modified pi-backdoor admissible set Z for (X, Y).

    Returns a (frozen) set Z s.t. (Y _||_ X | Z) in (G^{E*})_underline{X}, or
    None if no such set exists in the candidate pool.

    The candidate pool defaults to observed non-descendants of ``X`` in the
    *regime graph*.  A user-supplied pool is validated against the same
    observability and non-descendancy restrictions.
    """
    E_star = [tuple(edge) for edge in E_star]
    G_modified = regime_graph(G, E_star)
    observed_set = frozenset(observed) if observed is not None else G.V
    if candidate_Z is None:
        candidate_Z = observed_set - {X, Y} - G_modified.de(X)
    candidate_Z = frozenset(candidate_Z)
    invalid = (
        (candidate_Z - observed_set)
        | (candidate_Z & G_modified.de(X))
        | (candidate_Z & {X, Y})
    )
    if invalid:
        raise ValueError(
            "Policy contexts must be observed non-descendants of X; "
            f"invalid={sorted(invalid)}"
        )
    candidate_Z = sorted(candidate_Z)
    G_pi = regime_underbar(G, E_star, X)
    sizes = range(len(candidate_Z) + 1) if prefer_minimal \
        else range(len(candidate_Z), -1, -1)
    for size in sizes:
        for Z in combinations(candidate_Z, size):
            if G_pi.independent({Y}, {X}, set(Z)):
                return frozenset(Z)
    return None


# --- End-to-end imitator policy builder (paper's `prop:regime-imitating-policy`) ---

def find_replay_policy_context(G, E_star, X, Y, candidate_Z=None, observed=None,
                               *, pre_action_readable=None):
    """Sufficient C3 construction, including the no-directed-effect case.

    None means this constructor is unresolved, not impossibility of imitation.
    Candidate contexts must also be physically available before choosing X.
    """
    edges = tuple(tuple(e) for e in E_star)
    modified = regime_graph(G, edges)
    observed = frozenset(G.V if observed is None else observed)
    if X == Y or X not in G.V or Y not in G.V or X not in observed:
        raise ValueError("Distinct graph variables X,Y and observed X are required")
    if not observed <= G.V or any(e[1] == X for e in edges):
        raise ValueError("Invalid observed set or regime edges into X")
    if pre_action_readable is not None:
        readable = frozenset(pre_action_readable)
        if not readable <= G.V:
            raise ValueError("Unknown variable in pre-action read capability")
        if candidate_Z is None:
            candidate_Z = observed - {X, Y} - modified.de(X)
        candidate_Z = frozenset(candidate_Z)
        if not candidate_Z <= observed - {X, Y} - modified.de(X):
            raise ValueError("Policy contexts must be observed non-descendants of X")
        candidate_Z = candidate_Z & readable
    # Validate supplied contexts even when the no-effect branch ignores them.
    Z = find_regime_pi_backdoor(G, edges, X, Y, candidate_Z=candidate_Z,
                               observed=observed)
    if Y not in modified.de(X):
        return frozenset()
    return Z

def build_imitator_policy(expert_scm: StructuralCausalModel,
                          E_star: Iterable[Tuple[str, str]],
                          a_prime: Mapping[Tuple[str, str], Any],
                          X: str, Y: str,
                          candidate_Z: Optional[Iterable[str]] = None,
                          ) -> Tuple[Policy, frozenset]:
    """Build the imitator's policy and conditioning set per `prop:regime-imitating-policy`.

    Steps:
      1. Use an empty context if X has no directed effect on Y; otherwise
         find a regime-modified pi-backdoor admissible set Z.
      2. Compute P^{regime}(X | Z) analytically from the expert's SCM under the
         expert's ctf-Rand actions (E^*, a').
      3. Wrap as a `Policy` for downstream simulation.

    Returns
    -------
    policy : Policy
        With policy.X = X, policy.Z = Z (sorted), policy.cpt = P^{regime}(X|Z).
    Z : frozenset
        The admissible set found.

    Raises
    ------
    ValueError
        If inputs are inconsistent or neither sufficient construction applies.
    """
    G = expert_scm.G
    E_star = [tuple(e) for e in E_star]
    a_prime = {tuple(e): v for e, v in a_prime.items()}
    if frozenset(E_star) != frozenset(a_prime):
        raise ValueError("Injected values must assign exactly the specified regime edges")
    Z = find_replay_policy_context(G, E_star, X, Y, candidate_Z=candidate_Z)
    if Z is None:
        raise ValueError(
            f"No regime-modified pi-backdoor admissible set for ({X}, {Y}); "
            f"the sufficient C3 construction is unresolved, not a proof of impossibility.")
    Z_sorted = tuple(sorted(Z))
    cpt = cpt_from_scm(expert_scm, X, Z_sorted, ctf_intervention=a_prime)
    return Policy(X=X, Z=Z_sorted, cpt=cpt), Z


def build_imitator_policy_from_distribution(
    G: CausalDiagram,
    E_star: Iterable[Tuple[str, str]],
    p_regime: Mapping[Tuple[Any, ...], float],
    var_order: Iterable[str],
    domains: Mapping[str, Tuple[Any, ...]],
    X: str,
    Y: str,
    candidate_Z: Optional[Iterable[str]] = None,
    *, pre_action_readable: Optional[Iterable[str]] = None,
) -> Tuple[Policy, frozenset]:
    """Construct the imitating policy from observed regime data only."""
    order = tuple(var_order)
    Z = find_replay_policy_context(
        G,
        E_star,
        X,
        Y,
        candidate_Z=candidate_Z,
        observed=order,
        pre_action_readable=pre_action_readable,
    )
    if Z is None:
        raise ValueError(
            f"C3 unresolved: no sufficient policy construction for ({X}, {Y})"
        )
    Z_sorted = tuple(sorted(Z))
    cpt = cpt_from_distribution(
        p_regime,
        order,
        X,
        Z_sorted,
        domains,
    )
    return Policy(X=X, Z=Z_sorted, cpt=cpt), Z


__all__ = [
    "Policy",
    "cpt_from_scm",
    "cpt_from_data",
    "cpt_from_distribution",
    "query_with_policy",
    "sample_with_policy",
    "find_regime_pi_backdoor",
    "find_replay_policy_context",
    "build_imitator_policy",
    "build_imitator_policy_from_distribution",
]
