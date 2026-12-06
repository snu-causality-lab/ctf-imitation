"""Population and sample CI diagnosis for the modified edge set.

The sound algorithm has two phases.

1. Robust single-edge tests classify edges whose membership cannot be
   affected by simultaneous modifications.
2. Every remaining *joint* edge set is compared with the complete observed
   CI signature of the regime distribution.

The second phase is essential.  A component-wise comparison of a few
single-edge tests is not complete in the presence of collective
interference, and it cannot recover an edge set that is visible only after
several edges are removed together.
"""
from __future__ import annotations
from itertools import combinations, product
from math import isfinite
from typing import Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Set, Tuple

from model import CausalDiagram
from ctf_intervention import regime_graph


Edge = Tuple[str, str]
DiagnosticTest = Tuple[str, str, FrozenSet[str]]   # (C, D, S)
RegimeOracle = Callable[[str, str, FrozenSet[str]], bool]
CIStatement = DiagnosticTest
FeasibleEdgeSet = Callable[[FrozenSet[Edge]], bool]


class UntestableCIError(ValueError):
    """A required sample CI statement has no usable degrees of freedom."""


class UnresolvedCIError(UntestableCIError):
    """A population CI statement cannot be decided at the given tolerances.

    In some cell the two sides of the CI equality differ by more than the
    relative tolerance, while their difference stays within the absolute
    tolerance.  A dependence carried by a value of very small probability
    has this form.  Callers must abstain, as they do for an untestable
    sample statement.
    """


def diagnose_or_abstain(*args, **kwargs):
    """Sample-caller boundary: unknown CI is neither dependence nor empty K."""
    try:
        result = diagnose(*args, **kwargs)
    except UntestableCIError as error:
        return {"E_hat": None, "K": None, "compatible_edge_sets": None, "U_undiag": None,
                "status": "ci_untestable", "error": str(error)}
    result["status"] = "tested"
    return result


def _projected_regime_graph(
    G: CausalDiagram,
    O: FrozenSet[str],
    E_star: Iterable[Edge] = (),
) -> CausalDiagram:
    """Return the latent projection of ``G^{E_star}`` onto ``O``."""
    if not O <= G.V:
        raise ValueError(f"Observed variables outside graph: {sorted(O - G.V)}")
    return regime_graph(G, E_star).latent_projection(O)


def all_ci_statements(O: Iterable[str]) -> Tuple[CIStatement, ...]:
    """Enumerate the complete singleton-pair CI basis on ``O``.

    For an ADMG, set-valued m-separation is equivalent to pairwise
    m-separation, so all unordered singleton pairs and every conditioning
    subset form a complete graphical CI signature.
    """
    observed = tuple(sorted(set(O)))
    statements: List[CIStatement] = []
    for i, C in enumerate(observed):
        for D in observed[i + 1:]:
            rest = tuple(v for v in observed if v not in (C, D))
            for size in range(len(rest) + 1):
                for S in combinations(rest, size):
                    statements.append((C, D, frozenset(S)))
    return tuple(statements)


def graph_ci_signature(
    G: CausalDiagram,
    O: Iterable[str],
    E_star: Iterable[Edge] = (),
    statements: Optional[Iterable[CIStatement]] = None,
) -> FrozenSet[CIStatement]:
    """Complete observed CI signature implied by ``G^{E_star}``."""
    O_frozen = frozenset(O)
    projected = _projected_regime_graph(G, O_frozen, E_star)
    basis = tuple(statements) if statements is not None else all_ci_statements(O_frozen)
    return frozenset(
        (C, D, frozenset(S))
        for C, D, S in basis
        if projected.independent({C}, {D}, frozenset(S))
    )


def oracle_ci_signature(
    O: Iterable[str],
    oracle: RegimeOracle,
    statements: Optional[Iterable[CIStatement]] = None,
) -> FrozenSet[CIStatement]:
    """Evaluate the complete observed CI signature using a data oracle."""
    basis = tuple(statements) if statements is not None else all_ci_statements(O)
    return frozenset(
        (C, D, frozenset(S))
        for C, D, S in basis
        if oracle(C, D, frozenset(S))
    )


# -----------------------------------------------------------------------------
# Step 1: Diagnostic-test construction
# -----------------------------------------------------------------------------

def _holds_diag_test(G_obs: CausalDiagram, G_regime: CausalDiagram,
                     C: str, D: str, S: FrozenSet[str]) -> bool:
    """Both conditions of `def:diagnostic-test`:
    (i)  C _||_ D | S    in regime-projected graph,
    (ii) C not _||_ D | S in natural projected graph.
    """
    return (G_regime.independent({C}, {D}, S)
            and not G_obs.independent({C}, {D}, S))


def find_diagnostic_tests(
    G: CausalDiagram,
    O: Iterable[str],
    e: Edge,
) -> List[DiagnosticTest]:
    """Return every single-edge diagnostic test for ``e``.

    Direct tests are ordered first, followed by indirect tests; each group is
    ordered by conditioning-set size.  Returning all tests lets the caller
    choose a robust alternative instead of accidentally committing to the
    first non-robust separator.
    """
    O = frozenset(O)
    A, B = e
    G_obs = _projected_regime_graph(G, O)
    G_regime = _projected_regime_graph(G, O, [e])
    direct: List[DiagnosticTest] = []
    indirect: List[DiagnosticTest] = []

    O_sorted = sorted(O)
    for i, C in enumerate(O_sorted):
        for D in O_sorted[i + 1:]:
            S_pool = tuple(v for v in O_sorted if v not in (C, D))
            for size in range(len(S_pool) + 1):
                for S_tuple in combinations(S_pool, size):
                    S = frozenset(S_tuple)
                    if not _holds_diag_test(G_obs, G_regime, C, D, S):
                        continue
                    test = (C, D, S)
                    if {C, D} == {A, B} and A in O and B in O:
                        direct.append(test)
                    else:
                        indirect.append(test)
    key = lambda t: (len(t[2]), t[0], t[1], tuple(sorted(t[2])))
    return sorted(direct, key=key) + sorted(indirect, key=key)


def find_diagnostic_test(G: CausalDiagram, O: FrozenSet[str],
                         e: Edge) -> Optional[DiagnosticTest]:
    """Backward-compatible first-test wrapper."""
    tests = find_diagnostic_tests(G, O, e)
    return tests[0] if tests else None


# -----------------------------------------------------------------------------
# Step 2: Robustness classification
# -----------------------------------------------------------------------------

def is_robust(G: CausalDiagram, candidate_set: Iterable[Edge],
              e_i: Edge, tau_i: DiagnosticTest,
              O: Optional[Iterable[str]] = None) -> bool:
    r"""`def:robust-test`: tau_i is robust w.r.t. E iff
        C_i not _||_ D_i | S_i  in  (G^{E\{e_i}})_O.
    """
    C, D, S = tau_i
    others = [e for e in candidate_set if e != e_i]
    observed = frozenset(O) if O is not None else G.V
    G_worst = _projected_regime_graph(G, observed, others)
    return not G_worst.independent({C}, {D}, S)


# -----------------------------------------------------------------------------
# Step 3: Interference graph
# -----------------------------------------------------------------------------

def pairwise_interferes(G: CausalDiagram, e_j: Edge,
                        tau_i: DiagnosticTest,
                        O: Optional[Iterable[str]] = None) -> bool:
    """`def:pairwise-interference`: e_j interferes with tau_i iff
        C_i _||_ D_i | S_i  in  G^{e_j}_O.
    """
    C, D, S = tau_i
    observed = frozenset(O) if O is not None else G.V
    G_j = _projected_regime_graph(G, observed, [e_j])
    return G_j.independent({C}, {D}, S)


def build_interference_graph(G: CausalDiagram,
                             non_robust: Iterable[Edge],
                             tests: Dict[Edge, DiagnosticTest],
                             O: Optional[Iterable[str]] = None,
                             ) -> Dict[Edge, Set[Edge]]:
    """`def:interference-graph`: undirected H on `non_robust` with
       (e_i, e_j) iff e_j interferes with tau_i OR e_i interferes with tau_j.
    """
    non_robust = list(non_robust)
    adj: Dict[Edge, Set[Edge]] = {e: set() for e in non_robust}
    for i, e_i in enumerate(non_robust):
        for e_j in non_robust[i + 1:]:
            if (pairwise_interferes(G, e_j, tests[e_i], O)
                    or pairwise_interferes(G, e_i, tests[e_j], O)):
                adj[e_i].add(e_j)
                adj[e_j].add(e_i)
    return adj


def connected_components(adj: Dict[Edge, Set[Edge]]) -> List[FrozenSet[Edge]]:
    """Standard CC on the interference graph."""
    seen: Set[Edge] = set()
    out: List[FrozenSet[Edge]] = []
    for v in adj:
        if v in seen:
            continue
        comp: Set[Edge] = set()
        stack = [v]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            comp.add(x)
            stack.extend(adj[x] - seen)
        out.append(frozenset(comp))
    return out


# -----------------------------------------------------------------------------
# Steps 4 & 5: regime-data evaluation and component resolution
# -----------------------------------------------------------------------------

def _ci_pattern_matches(G: CausalDiagram,
                        subset: FrozenSet[Edge],
                        tests: Dict[Edge, DiagnosticTest],
                        oracle: RegimeOracle,
                        O: Optional[Iterable[str]] = None) -> bool:
    """Predict the CI pattern of regime graph G^subset on the test
    statements of `tests`, and compare with the oracle's verdict.

    Returns True iff the prediction matches the oracle on every test.
    """
    observed = frozenset(O) if O is not None else G.V
    G_sub = _projected_regime_graph(G, observed, subset)
    for e, (C, D, S) in tests.items():
        predicted = G_sub.independent({C}, {D}, S)
        observed = oracle(C, D, S)
        if predicted != observed:
            return False
    return True


def resolve_component(G: CausalDiagram,
                      component: FrozenSet[Edge],
                      tests: Dict[Edge, DiagnosticTest],
                      oracle: RegimeOracle,
                      O: Optional[Iterable[str]] = None,
                      ) -> List[FrozenSet[Edge]]:
    """Local component enumeration helper.

    This helper is sound as a factor of the global search only after the
    paper's component-separability premise has been verified.  The top-level
    :func:`diagnose` function does not rely on it.

    A return value of length greater than one establishes ambiguity only for
    this local test vector; it is not by itself failure of intrinsic C1.
    """
    comp_tests = {e: tests[e] for e in component}
    matches: List[FrozenSet[Edge]] = []
    comp_list = list(component)
    for size in range(len(comp_list) + 1):
        for subset_tuple in combinations(comp_list, size):
            subset = frozenset(subset_tuple)
            if _ci_pattern_matches(G, subset, comp_tests, oracle, O):
                matches.append(subset)
    return matches


# -----------------------------------------------------------------------------
# Top-level: full Alg 1
# -----------------------------------------------------------------------------

def diagnose(G: CausalDiagram,
             O: Iterable[str],
             candidate_edges: Iterable[Edge],
             regime_oracle: RegimeOracle,
             feasible_edge_set: Optional[FeasibleEdgeSet] = None,
             ) -> Dict:
    """Globally sound CI diagnosis (full Algorithm 1).

    Parameters
    ----------
    G : CausalDiagram
        Natural causal diagram (directed + bidirected).
    O : iterable of str
        Observed variables.
    candidate_edges : iterable of (A, B) tuples
        The candidate-edge set E that the imitator considers as potentially
        modified by the expert.
    regime_oracle : callable (C, D, S) -> bool
        Returns True iff C _||_ D | S holds in the expert's regime
        distribution P^{regime}(O).  Use `oracle_from_regime_graph` for
        oracle (faithfulness-assumed) testing.
    feasible_edge_set : callable, optional
        Membership oracle for the *declared* expert-feasible family. The CI
        algorithm does not infer physical capabilities. If omitted, every
        subset of ``candidate_edges`` is explicitly treated as declared
        feasible; this is not a conflict-freeness certificate.

    Returns
    -------
    dict with keys:
        E_hat : frozenset or None
            The unique compatible modified edge set, or ``None``.
        compatible_edge_sets : list of frozenset
            Every feasible joint edge set whose *complete* graphical CI
            signature equals the population regime CI signature.
        U_undiag : frozenset
            Candidate edges whose membership varies across the compatible
            global family (or all unresolved edges if no candidate matches).
        tests : dict {edge: (C, D, S)}
            The diagnostic tests built per candidate edge.
        robust : list of edges
            Edges with robust tests.
        non_robust : list of edges
            Edges left for the global joint search.
        components : list of frozenset of edges
            Pairwise-interference components, reported only as a heuristic.
        equivalence_classes : list of (component, list_of_subsets)
            Backward-compatible representation of the global compatible
            family on unresolved edges.  ``compatible_edge_sets`` is the
            canonical output.
    """
    O = frozenset(O)
    candidate_edges = [tuple(e) for e in candidate_edges]
    if len(set(candidate_edges)) != len(candidate_edges):
        raise ValueError("candidate_edges contains duplicates")
    invalid = [e for e in candidate_edges if len(e) != 2 or not G.has_edge(*e)]
    if invalid:
        raise ValueError(f"Invalid candidate directed edges: {invalid}")
    candidate_set = set(candidate_edges)
    if feasible_edge_set is None:
        feasible = lambda _: True
        feasibility_scope = (
            "all candidate subsets declared feasible; physical "
            "realizability not checked"
        )
    else:
        feasible = feasible_edge_set
        feasibility_scope = "caller-supplied feasible-edge-set oracle"

    # --- Steps 1-2: find a robust test if one exists.  A first-found
    # non-robust test is retained only for diagnostics/heuristics.
    tests: Dict[Edge, DiagnosticTest] = {}
    all_tests: Dict[Edge, List[DiagnosticTest]] = {}
    robust_tests: Dict[Edge, DiagnosticTest] = {}
    for e in candidate_edges:
        candidates = find_diagnostic_tests(G, O, e)
        all_tests[e] = candidates
        if candidates:
            tests[e] = candidates[0]
        for tau in candidates:
            if is_robust(G, candidate_set, e, tau, O):
                robust_tests[e] = tau
                tests[e] = tau
                break

    robust = [e for e in candidate_edges if e in robust_tests]
    non_robust = [e for e in candidate_edges if e not in robust_tests]

    # Pairwise components are reported as a cost heuristic only.  They are
    # never used to factor the correctness-critical global search.
    heuristic_tests = {e: tests[e] for e in non_robust if e in tests}
    adj = build_interference_graph(G, heuristic_tests, heuristic_tests, O)
    components = connected_components(adj) if non_robust else []

    # --- Robust fast path
    R_plus: Set[Edge] = set()
    R_minus: Set[Edge] = set()
    for e in robust:
        C, D, S = robust_tests[e]
        if regime_oracle(C, D, S):
            R_plus.add(e)
        else:
            R_minus.add(e)

    # --- Global complete-signature comparison
    unresolved = [e for e in candidate_edges if e not in R_plus | R_minus]
    basis = all_ci_statements(O)
    observed_signature = oracle_ci_signature(O, regime_oracle, basis)
    compatible: List[FrozenSet[Edge]] = []
    for size in range(len(unresolved) + 1):
        for chosen in combinations(unresolved, size):
            edge_set = frozenset(R_plus | set(chosen))
            if not feasible(edge_set):
                continue
            if graph_ci_signature(G, O, edge_set, basis) == observed_signature:
                compatible.append(edge_set)

    E_hat = compatible[0] if len(compatible) == 1 else None
    varying: Set[Edge] = set()
    if compatible:
        for e in candidate_edges:
            membership = {e in edge_set for edge_set in compatible}
            if len(membership) > 1:
                varying.add(e)
    else:
        varying.update(unresolved)

    equivalence_classes: List[Tuple[FrozenSet[Edge], List[FrozenSet[Edge]]]] = []
    if len(compatible) != 1:
        equivalence_classes.append(
            (frozenset(unresolved), [frozenset(e - R_plus) for e in compatible])
        )

    return {
        "E_hat": E_hat,
        "compatible_edge_sets": compatible,
        "K": compatible,
        "U_undiag": frozenset(varying),
        "tests": tests,
        "all_tests": all_tests,
        "robust_tests": robust_tests,
        "robust": robust,
        "non_robust": non_robust,
        "components": components,
        "equivalence_classes": equivalence_classes,
        "R_plus": frozenset(R_plus),
        "R_minus": frozenset(R_minus),
        "observed_ci_signature": observed_signature,
        "ci_basis_size": len(basis),
        "feasibility_scope": feasibility_scope,
    }


# -----------------------------------------------------------------------------
# Oracle constructors
# -----------------------------------------------------------------------------

def oracle_from_regime_graph(G: CausalDiagram,
                             true_E_star: Iterable[Edge]) -> RegimeOracle:
    """Build a CI oracle from the *true* regime graph.

    Under Markov + faithfulness, for variables in O,
        C _||_ D | S  in  P^{regime}(O)
    is equivalent to d-separation in the true regime graph G^{E*}.
    """
    G_true = regime_graph(G, list(true_E_star))

    def oracle(C: str, D: str, S: FrozenSet[str]) -> bool:
        return G_true.independent({C}, {D}, frozenset(S))

    return oracle


# -----------------------------------------------------------------------------
# Exact population-distribution oracle
# -----------------------------------------------------------------------------

def oracle_from_distribution(
    distribution: Mapping[Tuple, float],
    var_order: Iterable[str],
    domains: Optional[Mapping[str, Tuple]] = None,
    atol: float = 1e-10,
    rtol: float = 1e-9,
) -> RegimeOracle:
    """Build a discrete CI oracle from a population joint law.

    Unlike :func:`oracle_from_regime_graph`, this constructor does not receive
    the true modified edge set.  It is therefore the appropriate oracle for
    population end-to-end experiments based on observed regime data.

    For every stratum ``s`` of positive mass and every cell ``(c, d)``, the
    oracle compares ``P(c,d,s) P(s)`` with ``P(c,s) P(d,s)``.  A difference
    above ``atol`` in any cell is dependence.  Otherwise the statement is
    independence only if the two sides of every cell also agree to within
    the fraction ``rtol`` of the larger side.  A cell that passes the
    absolute comparison and fails the relative one is undecided, and the
    oracle raises :class:`UnresolvedCIError`.  With the absolute comparison
    alone, a strong dependence on a value of probability near ``atol`` would
    be reported as independence.

    The answers are therefore exact only up to these two tolerances.  Masses
    must be accurate to well below ``rtol`` in relative terms; a mass that is
    zero in the population must be given as zero.
    """
    order = tuple(var_order)
    if len(set(order)) != len(order):
        raise ValueError("var_order contains duplicates")
    index = {v: i for i, v in enumerate(order)}
    joint = {tuple(row): float(p) for row, p in distribution.items()}
    if any(len(row) != len(order) for row in joint):
        raise ValueError("A distribution row does not match var_order")
    if any(not isfinite(p) or p < 0 for p in joint.values()):
        raise ValueError("distribution masses must be finite and nonnegative")
    total = sum(joint.values())
    if abs(total - 1.0) > max(atol, 1e-8):
        raise ValueError(f"distribution mass sums to {total}, not 1")

    if domains is None:
        domain_map = {
            v: tuple(sorted({row[index[v]] for row in joint}))
            for v in order
        }
    else:
        domain_map = {v: tuple(domains[v]) for v in order}
        for row, mass in joint.items():
            if mass > 0 and any(row[index[v]] not in domain_map[v] for v in order):
                raise ValueError(
                    f"Row {row!r} has positive mass outside the declared domains"
                )

    def oracle(C: str, D: str, S: FrozenSet[str]) -> bool:
        if C == D or C in S or D in S:
            raise ValueError("CI statement must use disjoint variables")
        unknown = ({C, D} | set(S)) - set(order)
        if unknown:
            raise ValueError(f"Unknown variables in CI statement: {unknown}")

        c_i, d_i = index[C], index[D]
        S_order = tuple(sorted(S))
        s_idx = tuple(index[v] for v in S_order)
        p_cds: Dict[Tuple, float] = {}
        p_cs: Dict[Tuple, float] = {}
        p_ds: Dict[Tuple, float] = {}
        p_s: Dict[Tuple, float] = {}
        for row, mass in joint.items():
            s_val = tuple(row[i] for i in s_idx)
            c_val, d_val = row[c_i], row[d_i]
            p_cds[(c_val, d_val, s_val)] = (
                p_cds.get((c_val, d_val, s_val), 0.0) + mass
            )
            p_cs[(c_val, s_val)] = p_cs.get((c_val, s_val), 0.0) + mass
            p_ds[(d_val, s_val)] = p_ds.get((d_val, s_val), 0.0) + mass
            p_s[s_val] = p_s.get(s_val, 0.0) + mass

        s_domains = [domain_map[v] for v in S_order]
        strata = product(*s_domains) if S_order else [()]
        undecided = None
        for s_val in strata:
            s_key = tuple(s_val)
            ps = p_s.get(s_key, 0.0)
            if ps <= 0.0:
                continue
            for c_val in domain_map[C]:
                for d_val in domain_map[D]:
                    lhs = p_cds.get((c_val, d_val, s_key), 0.0) * ps
                    rhs = (
                        p_cs.get((c_val, s_key), 0.0)
                        * p_ds.get((d_val, s_key), 0.0)
                    )
                    gap = abs(lhs - rhs)
                    if gap > atol:
                        return False
                    if undecided is None and gap > rtol * max(lhs, rhs):
                        undecided = (c_val, d_val, s_key, lhs, rhs)
        if undecided is not None:
            c_val, d_val, s_key, lhs, rhs = undecided
            raise UnresolvedCIError(
                f"Unresolved CI: {C} _||_ {D} | {sorted(S)}. At {C}={c_val!r}, "
                f"{D}={d_val!r}, stratum {s_key!r} the two sides are {lhs:.6g} "
                f"and {rhs:.6g}: within atol={atol:g} but not within "
                f"rtol={rtol:g}"
            )
        return True

    return oracle


# -----------------------------------------------------------------------------
# Sample-based CI oracle (G^2 test)
# -----------------------------------------------------------------------------

def _g2_statistic(data, c_col: int, d_col: int,
                  s_cols: List[int],
                  domains: Mapping[int, Tuple]) -> Tuple[float, int]:
    """Compute the G^2 (likelihood-ratio) statistic for C _||_ D | S
    on discrete sample data, plus its degrees of freedom.

    `data` is an (n, p) integer array; `c_col`, `d_col`, `s_cols` index
    columns; `domains` gives the value set for each column index.
    """
    import numpy as np  # local import to avoid hard dep at module load
    from itertools import product

    if data.shape[0] == 0:
        return 0.0, 0

    c_dom = domains[c_col]
    d_dom = domains[d_col]
    s_dom = [domains[ci] for ci in s_cols]

    g2 = 0.0
    df = 0

    strata = list(product(*s_dom)) if s_cols else [()]
    for s_vals in strata:
        if s_cols:
            mask = np.ones(data.shape[0], dtype=bool)
            for col, val in zip(s_cols, s_vals):
                mask &= (data[:, col] == val)
        else:
            mask = np.ones(data.shape[0], dtype=bool)

        n_s = int(mask.sum())
        if n_s == 0:
            continue

        d_c = data[mask, c_col]
        d_d = data[mask, d_col]

        # Counts within stratum.
        observed_c = {ci: int((d_c == ci).sum()) for ci in c_dom}
        observed_d = {di: int((d_d == di).sum()) for di in d_dom}

        # Effective dimensions: only categories that actually occurred.
        eff_c = sum(1 for v in observed_c.values() if v > 0)
        eff_d = sum(1 for v in observed_d.values() if v > 0)
        if eff_c < 2 or eff_d < 2:
            continue  # degenerate stratum; contributes 0 dof
        df += (eff_c - 1) * (eff_d - 1)

        for ci in c_dom:
            n_i = observed_c[ci]
            if n_i == 0:
                continue
            for di in d_dom:
                n_j = observed_d[di]
                if n_j == 0:
                    continue
                n_ij = int(((d_c == ci) & (d_d == di)).sum())
                if n_ij == 0:
                    continue
                expected = n_i * n_j / n_s
                g2 += 2.0 * n_ij * np.log(n_ij / expected)

    return g2, df


def oracle_from_samples(data,
                        var_order: List[str],
                        domains: Mapping[str, Tuple],
                        alpha: float = 0.05) -> RegimeOracle:
    """Build a sample-based CI oracle using the G^2 (likelihood-ratio) test.

    Parameters
    ----------
    data : array-like of shape (n, |var_order|), integer entries
        Samples from the regime distribution.
    var_order : list of str
        Variable name per column of `data`.
    domains : mapping str -> tuple
        Possible values for each variable (used to define cell counts).
    alpha : float
        Significance level. The oracle returns True (cannot reject H_0:
        C independent of D given S) iff p-value > alpha.

    Notes
    -----
    Uses an asymptotic chi-squared(df) reference and nominal thresholds,
    not a uniform finite-sample error guarantee. A required statement with
    zero usable degrees of freedom raises UntestableCIError; sample callers
    must abstain rather than treat it as independence or dependence.
    """
    import numpy as np
    from scipy.stats import chi2 as _chi2

    arr = np.asarray(data)
    cols = {v: i for i, v in enumerate(var_order)}
    dom_idx = {cols[v]: tuple(domains[v]) for v in var_order}

    def oracle(C: str, D: str, S: FrozenSet[str]) -> bool:
        c_col = cols[C]
        d_col = cols[D]
        s_cols = [cols[v] for v in S]
        g2, df = _g2_statistic(arr, c_col, d_col, s_cols, dom_idx)
        if df == 0:
            raise UntestableCIError(f"Untestable CI: {C} _||_ {D} | {sorted(S)} (df=0)")
        p_value = float(_chi2.sf(g2, df))
        return p_value > alpha

    return oracle


__all__ = [
    "Edge", "DiagnosticTest", "RegimeOracle", "CIStatement",
    "FeasibleEdgeSet",
    "all_ci_statements", "graph_ci_signature", "oracle_ci_signature",
    "find_diagnostic_test", "find_diagnostic_tests", "is_robust",
    "pairwise_interferes", "build_interference_graph",
    "connected_components", "resolve_component",
    "diagnose", "oracle_from_regime_graph", "oracle_from_distribution",
    "oracle_from_samples", "UntestableCIError", "UnresolvedCIError",
    "diagnose_or_abstain",
]
