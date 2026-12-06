# Causal Imitation Learning under Realizable Counterfactual Actions

Code and computational checks for the paper.

## What is implemented

- **Edge-level ctf-Rand** (`ctf_intervention`) — each modified edge has its
  own injected value, so two channels from the same source can receive
  different values.
- **Globally sound C1 diagnosis** (`diagnostic`) — robust single-edge tests
  are a fast path; every unresolved joint edge set is compared using the
  complete observed CI signature.  Pairwise interference components are
  never used without a separability guarantee.  A caller-supplied
  feasible-edge-set oracle declares the expert capability class.
- **C2 value recovery** (`regime_recovery`) — for fully observed Markovian
  DAGs, the edge g-formula compares the full observed joint against the
  values allowed by `expert_feasible_regime(edges, values)`. Without that
  input, `compatible_values` is a domain outer set. A supported singleton
  identifies a value if every allowed alternative has been assessed.
- **Graph-sharp NDE bow bounds** (`partial_id_nde`) — the eight-state LP is
  over the bow c-component `(X,W_0,W_1)` and uses all `P(X,W)` constraints.
  The separate `T` mechanism is combined through the identified
  `P(T|X,W)` kernel.
- **C3 policy construction** (`soft_policy`) — the imitator CPT is built
  from the observed `P^regime(X|Z)`, with `Z` restricted to observed
  non-descendants excluding X,Y, available before deciding X. If no directed
  X-to-Y path remains, it uses unconditional `P^regime(X)` instead. Exactly
  zero-probability population context rows are completed uniformly; tiny
  positive rows at/below the numerical tolerance remain unresolved.
- **End-to-end pipeline** (`exact_regime_pipeline`) — executes
  C1 → conditional C2 → imitator feasibility → C3, stopping whenever the
  relevant compatibility set is not a singleton.

The hidden synthetic SCM is used only to generate and score experiments.
It is not passed to the C1/C2 estimator or the data-side policy builder.
Physical feasibility is likewise not learned from CI data. For the paper's
fixed edge-value regime class, each child mechanism is evaluated once in one
modified regime, so conflict-freeness holds by construction.
`certify_agent_feasible_regime` checks Select, the required edge operations,
Read, and two full-assignment certificates. `jointly_available(values)`
checks that operations can be used together. `joint_support(values)` checks
that the combined randomizer assigns positive probability to those values.
The synthetic point fixtures declare independent full-support devices.
This realizes the distribution of retained units. Enforcing the requested
value on every incoming unit requires an additional declared capability.
The optional conflict-free callback is only for a caller that adds constraints
outside this restricted class. C1 receives the declared feasible
edge-set family as an input: when no such family is supplied, it explicitly
treats every candidate subset as feasible rather than claiming to infer the
agent's hardware from CI data.

For physical C3 deployment, declare `pre_action_readable` and
`can_replace_mechanism` for the designated decision variable in addition to
`feasible_regime`, which checks the imitator's ability to execute the
recovered setting. The pipeline returns `policy_capabilities_unchecked` for
missing declarations, and `policy_mechanism_unavailable` for a denied action.
`c1_no_candidate` and `c2_no_candidate` denote empty compatibility sets.
`c1_ambiguous` and `c2_ambiguous` denote multiple possibilities. An
unsupported natural parent row returns `c2_unsupported` and records the
unassessed assignments. An opaque legacy C2 scorer returning neither a value
nor its candidate list yields `c2_unresolved`.

## Install

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
```

Python 3.9+ is supported; the locked environment was tested on Python 3.9.10.
The LP uses SciPy/HiGHS; CVXPY, ECOS, and SCS are not required.

## Reproduce the checks

```bash
# Unit and regression tests.
python -m unittest discover -s tests -v

# Population end-to-end table.
python experiments/module2_end_to_end.py

# Backward-compatible alias for the same table.
python experiments/module2_table.py

# Graph-oracle regression for C1, including collective multi-edge diagnosis.
python experiments/module2_diagnosis.py

# 1,000 random P(X,W) tables: LP versus attainable closed-form bounds.
python experiments/module2_lp_sharpness.py --K 1000

# Finite-sample C1→C2→C3 study.
python experiments/module2_empirical.py \
  --sample-sizes 500 2000 10000 --trials 100 \
  --familywise-alpha 0.05 --bootstrap-reps 100 --c2-stability 0.95

# Driving-style domain: population comparison (.2616/.2797/.2952/.3192)
# and the finite-sample C1-gated estimator (n=20000, 50 trials).
python experiments/module2_driving.py --trials 50 --n 20000

# Exact rational driving/separation ranges and equal-information bow comparison.
python experiments/module2_policy_scope.py

# Instrumented bow: reported instance plus the 96-variant sweep (27 pass).
python experiments/module2_instrumented_bow.py --sweep

# Reported baselines (behavior cloning and mechanism-replacement policies)
# on the benchmark rows; all analytic.
python experiments/module2_baselines.py

# Structural search reduction and near-faithfulness sensitivity.
python experiments/module2_alg1_cost.py --K 20 --Es 4 6 8 10 \
  --n-V 10 --n-edges 14 --n-bidir 2 --latent-frac 0.2
python experiments/module2_near_faithfulness.py --trials 200
```

Generated CSV files are written to `experiments/outputs/` by default.

## Interpretation

The population point-recovery rows require `|K|=1` for C1 and `|A|=1`
for C2 before a policy is built.  The NDE bow row reports the restricted
`(W,T)` outer value set separately from the richer `(X,W,T)` singleton C2
certificate. It still abstains because C1 is non-singleton. The simple strict-separation witness (gap .32) and its faithful
non-degenerate variant (gap .18896) are different SCMs. The latter is
checked by `module2_nondegenerate_witness.py`, including positivity and
observed faithfulness. Neither witness is treated as a generic
nonparametric C2 recovery result.

The sharpness claim for the bow LP is graph-relative: every feasible
eight-state point defines a canonical SCM on the single bow c-component.
The code does not infer graph sharpness merely from equality with a larger
outer relaxation.

A singleton CI family certifies intrinsic C1 only in the declared
candidate-wise regime-faithful class.  Without that assumption, it is the
unique faithful CI explanation and may not exclude an unfaithful numerical
alternative.

Theorem 15 gives necessary R1/R2 conditions for identifiable exact-regime
replay, sufficient R1/R2 conditions when no directed X-to-Y path remains,
and joint sufficiency of R1/R2/R3 generally. It does not assert general R3
necessity for prescribed finite domains, or R1/R2 necessity for reward-only
imitation. A `c3_failure` is an unresolved sufficient construction, not a
general impossibility certificate.

Sample CI uses asymptotic G-squared tests and nominal Bonferroni thresholds,
not a uniform finite-sample guarantee. Zero usable degrees of freedom raises
`UntestableCIError`; all empirical callers abstain (unknown K, not empty K).
Unobserved sample contexts are not claimed to have zero population support.

Driving is a recovery/replay validation, not a strict-separation witness:
ordinary X-policies span [.20363275904,.35536901504], containing the expert.
The finite-sample script uses two CI tests to deploy the fixed `X -> W`
target or abstain. It reports deployment coverage and conditional error
separately from the procedure using same-sample BC without edge replay on
abstentions. The latter has an unconditional reward score.

## Rebuttal experiments and stored records

The `experiments/rebuttal/` scripts preserve the original estimators and
add trial records, paired summaries, direct ordinary copying and active
calibration checks. The reporting harness abstains before C2 if either
required CI test is untestable; undefined tests are excluded from that
test's error-rate denominator and counted separately. The BC fallback
still supplies an unconditional score on every trial.

```bash
# Estimator/scorer parity and independent circuit-scoring checks.
python experiments/rebuttal/driving_followup.py --source . \
  --out-dir experiments/outputs/rebuttal/self-check --self-check

# Original 50 trials; separately seeded 200 trials per sample size.
python experiments/rebuttal/driving_followup.py --source . \
  --out-dir experiments/outputs/rebuttal --trials 50 --n 20000 --seed 20260101
python experiments/rebuttal/driving_followup.py --source . \
  --out-dir experiments/outputs/rebuttal --trials 200 --n 1000 5000 20000 \
  --seed 20261025

# Ordinary pi-backdoor copying, latent-source effect calibration and witnesses.
python experiments/rebuttal/additional_checks.py --source . \
  --out-dir experiments/outputs/rebuttal/additional

# Linux/POSIX bounded timing: fixed graph, varying unresolved candidates.
python experiments/rebuttal/unresolved_runtime.py \
  --out-dir experiments/outputs/rebuttal --timeout 3
```

Frozen compact records are in `rebuttal_results/`; reruns write elsewhere.
They include 650 driving trials, 600 latent-source calibration trials and
50 ordinary-copying baseline trials. Trial IDs, deployment-dependent
metrics, baseline pairs and summary means were checked. The 37 regression
tests and these reruns passed on a Linux CPU worker with Python 3.12.3,
NumPy 2.0.2, SciPy 1.13.1 and NetworkX 3.2.1. The original dependency lock
records its Python 3.9.10 environment; these are distinct tested runtimes.

`driving_n20000_seed20260101` reports 48/50 deployments and the paired
W-policy-error minus fallback-error interval [.018396902,.024853920].
`driving_n20000_seed20261025` reports 192/200, while the n=1000 run reports
39/200 and a worse unconditional fallback error than W replacement.
These are run-specific results, not a uniform finite-sample guarantee.
The direct ordinary copying policy uses X given R,T without replay;
BC uses X given R,T,V,P. Both differ from the replaying procedure.

The calibration script uses the faithful latent-source witness with given
targets and one expert/candidate sample per setting, without observing Y.
It measures effect-equivalent setting selection, not latent label
identification. It does not reproduce a tele-operation calibration study.

The timing script keeps ten chain nodes and two observed endpoints fixed.
All candidate cuts remain unresolved; every nonempty cut is a compatible
CI explanation. The independent reference output is that explicit set,
checked for every completed run. Times include the complete diagnosis call
and exclude graph/reference construction. This measures enumeration under
ambiguity, not unique recovery on 50-node graphs.

## Separate finite-sample and scaling experiments

The base seed 2026102701 follows the indices specified in each script. The
recorded environment was arm64 macOS, Python 3.9.10 and the pinned dependencies.
`rebuttal_results/followup/` contains 16,000 individual trial records, their
summaries, and 24 separately timed global-diagnosis calls. The protocol in
`experiments/followup/PROTOCOL.txt` specifies model parameters, CI denominators,
policy scores, and the distinct conditions for each stage. The driving fallback
in this group is direct copying on (R,T). The earlier base-seed-20261025
records use BC on (R,T,V,P) as the fallback. The finite-domain, discretized
Gaussian and graph-perturbation runs assess C2 conditional on a supplied target.
The 50-node local rule assumes fully observed DAGs and evaluates C1 alone.

Run from the extracted archive root. The offline record check uses Python's
standard library. Fresh trial outputs go to `experiments/outputs/followup/`.
Run the POSIX timing benchmark separately when measuring wall time.

```bash
python experiments/followup/check_records.py
python experiments/followup/audit.py
python experiments/followup/run_existing.py
python experiments/followup/run_calibration.py
python experiments/followup/run_domains.py
python experiments/followup/run_scalability.py
```

`rebuttal_results/point_task_aggregate.csv` contains nine aggregate rows from
an independent full point-task run (three tasks, three sample sizes and 100
trials per cell, including the 100-resample C2 bootstrap on eligible trials).
The file records C1, C2, end-to-end and reward summaries. The separate CI-only
audit used the same point-task seeds. Reproduce the aggregate from the archive
root with the original estimator and its default parameters.

```bash
python experiments/module2_empirical.py --out-dir experiments/outputs/point_task
```

## Deployment sensitivity

The fixed population driving policy is scored under intermittent
edge replay and a changed latent road-grip prevalence in separate arms.
`experiments/rebuttal/deployment_sensitivity_protocol.md` specifies the eight
population scenarios and their contemporaneous and original expert targets.
Generate a fresh CSV and verify it against the included records.

```bash
python experiments/rebuttal/deployment_sensitivity.py --output experiments/outputs/deployment_sensitivity.csv
```

## Finite-sample deployment checks

Driving C2 deploys only when the two conditional-TV scores differ by more
than 1e-12. It records the distance margin and abstains on ties, using the
specified fallback for unconditional scoring. The older row-wise records lack
a margin column. Rerunning all 650 trials with the original row generator
reproduced every archived field (numeric tolerance 1e-12), with zero ties.
The minimum TV margin across 650 was .28249. The separate count generator
reproduced all 2,200 driving trials, with zero ties and minimum margin .10709.
The corresponding scripts and frozen records are listed in the two sections
above; new diagnostics are written to the requested output directory.

The blinded driving evaluation uses four prespecified candidate targets,
100 trials per target at each of two sample sizes, with seed 20261202.
See `experiments/rebuttal/blinded_driving_protocol.md` for the reference
signatures and scoring targets. Compare the output to
`rebuttal_results/blinded_driving_{trials,summary}.csv`.

```bash
python experiments/rebuttal/blinded_driving.py --out-dir experiments/outputs/blinded
```

`tests/test_independent_point_fixture.py` uses explicit probability and
reward tables independent of the simulator for the natural law and two
intervened laws. `tests/test_camera_ready_capabilities.py` covers correlated
devices, positive support, pre-action read access and C2 tie behavior.

## Review archive

This archive contains reviewer-facing source, tests, dependency specifications,
the existing anonymized license and compact frozen trial records. It excludes
version-control history, large output trees, virtual environments, repository
pointers and maintainer packaging utilities. Reviewers can install
`requirements-lock.txt`, run the unit tests and execute the commands above.
