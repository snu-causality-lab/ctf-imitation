# Causal Imitation Learning under Realizable Counterfactual Actions

Code and stored experiment records for the AAAI-27 paper of the same title by
Yeahoon Kwon, Yesong Choe and Sanghack Lee.

An expert overrides selected causal mechanisms with fixed values. The imitator
knows the graph and observes two distributions, one from natural operation
and one from the expert's regime. The code follows the three stages of the
paper:

- **C1, where?** Find the overridden edges from the conditional
  independences of the expert's distribution (`diagnostic`).
- **C2, which value?** Recover the value injected on each of those edges
  (`regime_recovery`, `partial_id_nde`).
- **C3, how to act?** Build the policy that reproduces the expert's reward
  when the recovered override is installed (`soft_policy`).

This repository reproduces the experiments of the paper. It is not a
general-purpose library. `tests/test_independent_point_fixture.py` and
`tests/test_camera_ready_capabilities.py` are the shortest examples of calling
the pipeline.

The population pipeline computes in floating point. Its `success` status
means that C1 found one compatible edge set, C2 found one compatible
assignment with no unassessed alternatives, and C3 constructed a sufficient
policy under the declared execution capabilities. See
[Numerical tolerances](#numerical-tolerances) for the population comparisons.

## What is implemented

- **Edge-level ctf-Rand** (`ctf_intervention`) — each modified edge has its
  own injected value, so two channels from the same source can receive
  different values.
- **Globally sound C1 diagnosis** (`diagnostic`) — robust single-edge tests
  are a fast path; every unresolved joint edge set is compared using the
  complete observed CI signature.  Pairwise interference components are
  never used without a separability guarantee.  A caller-supplied
  feasible-edge-set oracle declares the expert capability class.  Soundness
  is relative to the CI oracle supplied; the oracle built from a numerical
  population law has the tolerances given below.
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
  C1 → conditional C2 → imitator feasibility → C3. C1 and C2 require unique
  recovery. C3 uses the first admissible context or the unconditional policy
  described above.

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
recovered setting. Without `feasible_regime`, the pipeline returns
`imitator_feasibility_unchecked`. Once replay feasibility is confirmed,
missing policy declarations yield `policy_capabilities_unchecked`, and
explicitly denying mechanism replacement yields
`policy_mechanism_unavailable`.
`c1_no_candidate` and `c2_no_candidate` denote empty compatibility sets.
`c1_ambiguous` and `c2_ambiguous` denote multiple possibilities.
`c1_unresolved` means that a CI statement could not be decided at the
numerical tolerances. An unsupported natural parent row returns
`c2_unsupported` and records the unassessed assignments. An opaque legacy C2
scorer returning neither a value nor its candidate list yields
`c2_unresolved`.

## Numerical tolerances

`oracle_from_distribution` reads conditional independence from a population
law. For each stratum `s` of positive mass and each cell `(c, d)`, it compares
`P(c,d,s) P(s)` with `P(c,s) P(d,s)`.

- A difference above the absolute tolerance (`atol`, called `ci_atol` in the
  pipeline; default `1e-10`) in any cell is a dependence.
- Otherwise the statement is an independence only if the two sides of every
  cell also agree to the relative tolerance (`rtol`, default `1e-9`).
- A statement that passes the first comparison and fails the second is left
  undecided. The oracle raises `UnresolvedCIError`, and the pipeline returns
  `c1_unresolved` without running C2 or C3.

The third case arises when a dependence involves a value of very small
probability. Take P(A=1) = 1e-11, P(B=1 | A=0) = .1 and P(B=1 | A=1) = .9.
The two sides differ by about 8e-12, which is below the absolute tolerance,
although one side is nine times the other. An absolute comparison alone
reports independence, and the pipeline then returns `success` with the edge
A -> B although that edge is intact. `tests/test_release_checks.py` holds
this example. Passing a smaller `ci_atol` resolves it as a dependence.

Two limits remain. A relative difference below `rtol` counts as equality, so
a weaker effect is treated as absent. Masses must be accurate to well below
`rtol` in relative terms, and a mass that is zero in the population must be
given as zero. Rounding noise in small masses can leave a CI statement
undecided.

C2 for fully observed Markovian graphs accepts a value when the predicted and
the observed regime law differ by at most `distribution_tolerance` (default
`1e-8`) in every cell. Two values that agree to that precision are both kept,
and the result is `c2_ambiguous`.

The population pipeline rejects laws with positive mass outside the declared
domains or with non-finite masses. Custom C2 assignments must use values in the
edge sources' declared domains. The NDE bow signatures require binary
`X`, `W` and `T` in both input laws.

The experiment scripts check their own fixed models with absolute tolerances,
for example 1e-9 for the driving model as stated in the paper. Those checks
are unchanged.

## Install

```bash
python3.13 -m venv venv
source venv/bin/activate
python -m pip install -r requirements-lock-py313.txt
python -m pip install -e . --no-deps
```

Use Python 3.13. `requirements-lock-py313.txt` pins the environment in which
this release was checked: Python 3.13.13, NumPy 2.4.6, SciPy 1.18.1 and
NetworkX 3.7 on arm64 macOS. `requirements-lock.txt` is the environment of
the experiments reported in the paper: Python 3.9.10, NumPy 2.0.2, SciPy
1.13.1 and NetworkX 3.2.1. Those pins predate Python 3.13 support in NumPy
and SciPy, so that file is for Python 3.9 to 3.12. `requirements.txt` lists
the direct dependencies; its only upper bound is NumPy below 2.5, for the
reason given under [Random streams](#random-streams).
The LP uses SciPy/HiGHS; CVXPY, ECOS, and SCS are not required.

## Check the installation

```bash
# Unit and regression tests.
python -m unittest discover -s tests -v

# Stored-record check. It recomputes the reported counts and reward gaps from
# the files in rebuttal_results/ and reruns no experiment.
python experiments/followup/check_records.py
```

Both finish within a few seconds.

## Random streams

The finite-sample experiments draw their samples with NumPy's
`Generator.multinomial`. From NumPy 2.5.0 on, that sampler returns other draws
for a small share of seeds. NumPy 2.0.2, 2.1.3, 2.2.6, 2.3.5 and 2.4.6 return
the same draws on a probe of 900 samples, and each of the two lock files
regenerates every stored trial record. This is why `requirements.txt` keeps
NumPy below 2.5.

With NumPy 2.5.5, 27 of the regenerated trials differ from the stored ones:
6 of the 650 driving trials with base seeds 20260101 and 20261025, 13 of the
2,200 follow-up driving trials, 4 of the 1,800 trials on larger discrete
domains, and 4 of the 800 blinded trials. The population results, the
calibration records and the stored-record check are unaffected. These
reported numbers change:

| Reported number | Stored record | NumPy 2.5.5 |
| --- | --- | --- |
| Driving, seed 20261025, n=20,000: deployments | 192 of 200 | 191 of 200 |
| Same run: fallback mean gap | .002430931 | .002714501 |
| Same run: W-policy mean gap | .023926325 | .023927187 |
| Same run: rejections of the true V-W null | 8 of 200 | 9 of 200 |
| Driving, seed 20261025, n=5,000: fallback mean gap | .014035218 | .014036241 |
| Same run: W-policy mean gap | .023979894 | .023987668 |
| Follow-up driving, n=20,000: gap of ordinary copying on the 197 deployed trials | .057591 | .057594 |
| Follow-up driving, n=20,000, flip probability .20: gap with replay on the 194 deployed trials | .003010 | .003011 |

Two stored values that the paper does not report also change. With four
states per variable and n=10,000, C1 recovers the target in 194 of 200 trials
where the stored record has 195. In the point-task aggregate, the mean reward
gap of two rows changes in the fifth decimal. Every other stored count stays
the same, including the 197 deployments and the blinded-target counts.

`tests/test_release_checks.py` regenerates one of the affected trials. That
test passes below NumPy 2.5 and is skipped with a message from 2.5 on.

## Reproduce the checks

Run every command from the repository root.

```bash
# Population end-to-end table.
python experiments/module2_end_to_end.py

# Backward-compatible alias for the same table.
python experiments/module2_table.py

# Graph-oracle regression for C1, including collective multi-edge diagnosis.
# The oracle and the candidates share one graph-separation routine, so this
# checks the search logic. tests/test_independent_point_fixture.py checks
# diagnosis against probability tables written out by hand.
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

# Instrumented bow: reported instance plus the sweep over 96 mechanism
# variants. 27 of them meet all six conditions: positivity, faithfulness of
# the natural law, faithfulness of the regime law, a single C1 answer, a
# single C2 answer, and a C3 reward gap below 1e-12.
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

### Experiments with stored records

These experiments keep their records in `rebuttal_results/`. With the
commands given here, a rerun writes under `experiments/outputs/` and leaves
`rebuttal_results/` untouched. The commands are in the sections below. The
results appear in the section "Experiments" of the paper and in the appendix
"Computational Details and Data Boundary" of its extended version.

| Script under `experiments/` | Reported result | Fresh output under `experiments/outputs/` | Stored record under `rebuttal_results/` |
| --- | --- | --- | --- |
| `rebuttal/driving_followup.py`, seed 20260101 | Driving at n=20,000: 48/50 deployments, with BC as the fallback | `rebuttal/driving_n20000_seed20260101.csv` | `driving_n20000_seed20260101.csv` |
| `rebuttal/driving_followup.py`, seed 20261025 | Driving at n=1,000, 5,000 and 20,000: 39, 152 and 192 deployments out of 200, with BC as the fallback | `rebuttal/driving_n{1000,5000,20000}_seed20261025.csv` | the same file names |
| `rebuttal/additional_checks.py` | Ordinary copying on (R,T) for the 50 trials of seed 20260101; latent-source calibration | `rebuttal/additional/` | `additional/` |
| `rebuttal/unresolved_runtime.py` | Run time with 2 to 8 unresolved candidates | `rebuttal/unresolved_runtime.csv` | `unresolved_runtime.csv`; times depend on the machine |
| `followup/run_existing.py` | Finite-sample C1 on the three point tasks; driving with ordinary copying as the fallback, 197/200 deployments at n=20,000; measurement noise | `followup/ci_point_*.csv`, `followup/driving_*.csv` | `followup/`, the same file names |
| `followup/run_calibration.py` | Active calibration with a known target. Two settings: 190/200, 200/200 and 200/200 exact selections at n=20, 100 and 1,000. Three settings at TV distance .05 and n=1,000: 171/200 effect-equivalent selections and 99/200 exact selections. | `followup/calibration_*.csv` | `followup/`, the same file names |
| `followup/run_domains.py` | Incorrect graphs, larger discrete domains and discretized Gaussian data | `followup/misspecification_*.csv`, `followup/categorical_*.csv`, `followup/continuous_*.csv` | `followup/`, the same file names |
| `followup/run_scalability.py` | Global diagnosis: 13.64 s mean at 12 nodes, time-outs at 15; local C1 rule: 96/100 at 50 nodes | `followup/scalability_*.csv` | `followup/`, the same file names; times depend on the machine |
| `module2_empirical.py` | Point tasks at n=10,000: end-to-end accuracy .99, .98 and .96 | `point_task/module2_empirical.csv` | `point_task_aggregate.csv` |
| `rebuttal/blinded_driving.py` | Blinded targets in driving | `blinded/blinded_driving_{trials,summary}.csv` | `blinded_driving_{trials,summary}.csv` |
| `rebuttal/deployment_sensitivity.py` | Execution failure and population shift in driving | `deployment_sensitivity.csv` | `deployment_sensitivity.csv` |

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

Theorem 14 gives necessary R1/R2 conditions for identifiable exact-regime
replay, sufficient R1/R2 conditions when no directed X-to-Y path remains,
and joint sufficiency of R1/R2/R3 generally. It does not assert general R3
necessity for prescribed finite domains, or R1/R2 necessity for reward-only
imitation. A `c3_failure` is an unresolved sufficient construction, not a
general impossibility certificate. The stored record
`rebuttal_results/additional/theorem_scope.json` and the script that writes
it call this theorem Theorem 15, its number in the reviewed version of the
paper, which also claimed that R3 is necessary.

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
metrics, baseline pairs and summary means were checked. The suite had 37
tests at that time. They and these reruns passed on a Linux CPU worker with
Python 3.12.3, NumPy 2.0.2, SciPy 1.13.1 and NetworkX 3.2.1. The original
dependency lock records its Python 3.9.10 environment; these are distinct
tested runtimes.

`driving_n20000_seed20260101` reports 48/50 deployments. For each trial the
absolute gap is the absolute difference between the deployed policy's
population expected reward and the expert's. The interval
[.018396902,.024853920] is an approximate 95% Student-t interval, over all
50 trials, for the W-policy gap minus the gap of the procedure with BC
fallback on the same samples.
`driving_n20000_seed20261025` reports 192/200 deployments, again with BC as
the fallback, while the n=1000 run reports 39/200 and a worse unconditional
fallback error than W replacement. The 197/200 deployments at n=20,000 belong
to a different run, with base seed 2026102701 and ordinary copying as the
fallback; see the next section.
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
records use BC on (R,T,V,P) as the fallback. At n=20,000 without measurement
noise, this run deploys in 197 of 200 trials. On those 197 trials the mean
absolute reward gap is .000123 with replay and .057591 with direct copying;
over all 200 trials, with direct copying on the three abstentions, it is
.000988. The finite-domain, discretized
Gaussian and graph-perturbation runs assess C2 conditional on a supplied target.
The 50-node local rule assumes fully observed DAGs and evaluates C1 alone.

Run from the repository root. The offline record check uses Python's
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
a separate full run of the point tasks (three tasks, three sample sizes and
100 trials per cell, including the 100-resample C2 bootstrap on eligible
trials). The run uses the original estimator with its default parameters and
seeds. It is a rerun, not an independent implementation.
The file records C1, C2, end-to-end and reward summaries. The separate CI-only
audit used the same point-task seeds. Reproduce the aggregate from the
repository root with the original estimator and its default parameters.

```bash
python experiments/module2_empirical.py --out-dir experiments/outputs/point_task
```

## Deployment sensitivity

The fixed population driving policy is scored under intermittent
edge replay and a changed latent road-grip prevalence in separate arms.
`experiments/rebuttal/deployment_sensitivity_protocol.md` specifies the eight
population scenarios and their contemporaneous and original expert targets.
The command writes `experiments/outputs/deployment_sensitivity.csv`; compare
it with `rebuttal_results/deployment_sensitivity.csv`. `--output` selects
another file.

```bash
python experiments/rebuttal/deployment_sensitivity.py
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

## Provenance

The first commit of this repository is the camera-ready state of the code.
The numbers in the paper were checked against the code archive built from
that state, whose suite has 46 tests. `archive_verification.json` records the
test counts and environments of the verification runs.

The release adds the following to that state. None of it changes a stored
record or a reported number.

- The population CI oracle leaves a statement undecided when it passes only
  the absolute tolerance, and the pipeline then returns `c1_unresolved`.
- The C1 oracle, the C2 routines and the bow bounds check declared domains
  and finite masses.
- `experiments/rebuttal/deployment_sensitivity.py` writes under
  `experiments/outputs/` by default.
- `requirements-lock-py313.txt` and `tests/test_release_checks.py` are new,
  and `requirements.txt` keeps NumPy below 2.5. That release had 57 tests.
- References to the paper use the numbers of its final version: Theorem 14,
  Propositions 10 and 12, and Figure 4 in Section 5. Stored records keep the
  numbers they were written with.

The release was checked with 26 commands, which cover every script named in
this README except the two timing scripts. Those two were run with the
Python 3.13 lock as well: the trials of the local C1 rule equal the stored
ones outside the time columns, and every timed run ends in the stored status.

- With `requirements-lock.txt` on Python 3.9.10, the release prints the same
  results and writes the same 42 output files as the camera-ready state,
  apart from elapsed-time fields.
- With `requirements-lock-py313.txt` on Python 3.13.13, every regenerated
  trial record equals the stored one. Against the Python 3.9.10 run, the
  output files agree except for elapsed-time fields, one plot image and the
  endpoints of t intervals, which differ by less than 1e-10 in relative terms.

## Citation

```bibtex
@inproceedings{kwon2027causal,
  title     = {Causal Imitation Learning under Realizable Counterfactual Actions},
  author    = {Kwon, Yeahoon and Choe, Yesong and Lee, Sanghack},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
