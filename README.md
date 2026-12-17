# Causal Imitation Learning Under Realizable Counterfactual Actions

Code and experiment records for the AAAI-27 paper by Yeahoon Kwon, Yesong
Choe, and Sanghack Lee.

The expert sends fixed values along selected causal edges. The imitator
knows the causal graph and has data from natural operation and from the
expert regime.

- **C1 — Where?** Find the edge sets compatible with the conditional
  independences (CI) in the expert distribution.
- **C2 — Which values?** Find the assignments of fixed values that match
  the expert distribution for a given edge set.
- **C3 — How to act?** Construct a policy to reproduce the expert's reward
  while replaying the recovered edge assignments, when the sufficient
  conditions in the paper apply.

## Quick start

From a checkout of this repository, create an environment with Python 3.13.

```bash
python3.13 -m venv venv
source venv/bin/activate
python -m pip install -r requirements-lock-py313.txt
python -m pip install -e . --no-deps
```

Run these commands from the repository root.

```bash
# Run the unit and regression tests.
python -m unittest discover -s tests -v

# Check counts and reward gaps from the stored follow-up records.
python experiments/followup/check_records.py

# Run the small population benchmark and write its CSV.
python experiments/module2_end_to_end.py
```

The test runner should report `OK`. The stored-record check should report
16,000 follow-up trials, 24 timing records, and nine point-task aggregates.
The population benchmark writes `experiments/outputs/module2_end_to_end.csv`.
For examples of calling the pipeline from Python, see the
[hand-tabulated fixture](tests/test_independent_point_fixture.py) and the
[feasibility tests](tests/test_camera_ready_capabilities.py).

The Python 3.13 lock was verified on arm64 macOS with Python 3.13.13, NumPy
2.4.6, SciPy 1.18.1, and NetworkX 3.7. The original experiment environment
used Python 3.9.10, NumPy 2.0.2, SciPy 1.13.1, and NetworkX 3.2.1. Use
[`requirements-lock.txt`](requirements-lock.txt) to reproduce that environment
with Python 3.9.10. [Random streams](#random-streams) explains the NumPy
version bound. The linear programs use SciPy's HiGHS solver.

## Reproduce the experiments

The table maps the experiments to the scripts and records used to reproduce
them. Run the commands below from the repository root. Generated files go
under `experiments/outputs/`. The [archived records](rebuttal_results/) are
the comparison data.

| Experiment and script | Result or setting | Generated files under `experiments/outputs/` | Archived records |
| --- | --- | --- | --- |
| [Driving, seed 20260101](experiments/rebuttal/driving_followup.py) | 48/50 replay deployments at n=20,000, with behavior cloning (BC) on (R,T,V,P) as fallback | `rebuttal/driving_n20000_seed20260101.csv` | [Trial CSV](rebuttal_results/driving_n20000_seed20260101.csv) |
| [Driving, seed 20261025](experiments/rebuttal/driving_followup.py) | 39/200, 152/200, and 192/200 replay deployments at n=1,000, 5,000, and 20,000, with the same BC fallback | `rebuttal/driving_n{1000,5000,20000}_seed20261025.csv` | [n=1,000](rebuttal_results/driving_n1000_seed20261025.csv), [n=5,000](rebuttal_results/driving_n5000_seed20261025.csv), [n=20,000](rebuttal_results/driving_n20000_seed20261025.csv) |
| [Driving and point-task CI, seed 2026102701](experiments/followup/run_existing.py) | 197/200 replay deployments at n=20,000 without measurement noise, with ordinary copying on (R,T) as fallback. Also includes measurement-noise runs and finite-sample CI on the three point tasks. | `followup/driving_*.csv`, `followup/ci_point_*.csv` | [Driving summary](rebuttal_results/followup/driving_summary.csv), [point-task CI summary](rebuttal_results/followup/ci_point_summary.csv) |
| [Ordinary copying and latent-source calibration](experiments/rebuttal/additional_checks.py) | Ordinary copying on (R,T) for the 50 trials at seed 20260101, plus calibration with a supplied target | `rebuttal/additional/` | [Records](rebuttal_results/additional/) |
| [Active calibration](experiments/followup/run_calibration.py) | Two settings at n=20, 100, and 1,000 give 190/200, 200/200, and 200/200 exact selections. Three settings at n=1,000 and total variation distance .05 from the nearest non-equivalent setting give 171/200 effect-equivalent selections and 99/200 exact selections. | `followup/calibration_*.csv` | [Summary](rebuttal_results/followup/calibration_summary.csv) |
| [Graph and domain sensitivity](experiments/followup/run_domains.py) | Incorrect graphs, larger discrete domains, and discretized Gaussian data | `followup/misspecification_*.csv`, `followup/categorical_*.csv`, `followup/continuous_*.csv` | [Misspecification](rebuttal_results/followup/misspecification_summary.csv), [categorical](rebuttal_results/followup/categorical_summary.csv), [continuous](rebuttal_results/followup/continuous_summary.csv) |
| [Point tasks](experiments/module2_empirical.py) | At n=10,000, end-to-end accuracy is .99 for single-edge tele-operation, .98 for two-edge tele-operation, and .96 for NDE without a bow. | `point_task/module2_empirical.csv` | [Aggregate CSV](rebuttal_results/point_task_aggregate.csv) |
| [Unresolved candidates](experiments/rebuttal/unresolved_runtime.py) | Runtime with 2 to 8 unresolved candidate edges | `rebuttal/unresolved_runtime.csv` | [Timing CSV](rebuttal_results/unresolved_runtime.csv) |
| [Scalability](experiments/followup/run_scalability.py) | In the archived runs, global diagnosis averages 13.64 s at 12 nodes and reaches the 15 s limit at 15 nodes. Local C1 recovers 96/100 targets at 50 nodes with n=20,000 and all directed edges as candidates. | `followup/scalability_*.csv` | [Global timings](rebuttal_results/followup/scalability_original.csv), [local trials](rebuttal_results/followup/scalability_local_trials.csv) |
| [Blinded driving](experiments/rebuttal/blinded_driving.py) | Four prespecified target sets, with seed 20261202 | `blinded/blinded_driving_{trials,summary}.csv` | [Trials](rebuttal_results/blinded_driving_trials.csv), [summary](rebuttal_results/blinded_driving_summary.csv) |
| [Deployment sensitivity](experiments/rebuttal/deployment_sensitivity.py) | Execution failures and changes in latent road-grip prevalence | `deployment_sensitivity.csv` | [Population results](rebuttal_results/deployment_sensitivity.csv) |

### Population benchmarks and point tasks

`python experiments/module2_table.py` is an alias for the population
benchmark in [Quick start](#quick-start).

```bash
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
  --familywise-alpha 0.05 --bootstrap-reps 100 --c2-stability 0.95 \
  --out-dir experiments/outputs/point_task

# Driving population rewards (.2616/.2797/.2952/.3192) and a finite-sample
# summary for the 50-trial run at n=20,000 and seed 20260101.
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

### Rebuttal experiments and stored records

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

The archived rebuttal runs include 650 driving trials, 600 latent-source
calibration trials, and 50 ordinary-copying baseline trials. Trial IDs,
deployment metrics, paired baselines, and summary means were verified.
See [Provenance](#provenance) for the verification environment.

Both driving scripts use the same seed and sampling scheme for the 50-trial
run. Use `driving_followup.py` to regenerate the per-trial archive. Compare
records with matching trial IDs and common columns. The new CSV also
includes the C2 distance margin and a tie flag.

The reward gap is the absolute difference between the policy's population
expected reward and the expert's. For seed 20260101, the approximate 95%
Student-t interval over the 50 paired trials is [.018396902, .024853920]
for the gap of the W-replacement policy minus the gap of replay with BC
fallback. At n=1,000 for seed 20261025, replay with BC fallback has a
larger all-trial gap than W replacement. Both comparisons describe the
specific benchmark runs.

Direct ordinary copying fits X given (R,T), while the BC baseline fits
X given (R,T,V,P). Both use the expert samples and act without an edge override.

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

### Separate finite-sample and scaling experiments

The follow-up archive contains 16,000 trial records, summaries, and 24
separately timed global-diagnosis calls. The [follow-up protocol](experiments/followup/PROTOCOL.txt)
defines the seed indexing, model parameters, test denominators, and scoring.
The larger-domain, discretized Gaussian, and graph-perturbation runs assess
C2 given a supplied target. The 50-node local rule evaluates C1 on fully
observed DAGs.

In the driving run at n=20,000 without measurement noise, the mean absolute
reward gap over the 197 replay deployments is .000123 with replay and
.057591 with direct copying on the same trials. With direct copying on the
three abstentions, the mean gap over all 200 trials is .000988.

The active calibration study counts effect-equivalent selections separately
from exact recovery of the generating input. In the three-setting example,
values 1 and 2 induce the same observed distribution and reward.

Fresh outputs go to `experiments/outputs/followup/`. The stored-record check
in [Quick start](#quick-start) uses only the Python standard library. Run
the POSIX timing benchmark separately when measuring wall time.

```bash
python experiments/followup/audit.py
python experiments/followup/run_existing.py
python experiments/followup/run_calibration.py
python experiments/followup/run_domains.py
python experiments/followup/run_scalability.py
```

`rebuttal_results/point_task_aggregate.csv` contains nine aggregate rows from
a separate full run of the point tasks (three tasks, three sample sizes and
100 trials per cell, including the 100-resample C2 bootstrap on eligible
trials). The point-task command above reproduces that setup with the default
base seed 20260101. The separate CI-only experiment uses the same models
and sample sizes with base seed 2026102701 and 200 trials per cell. The
full-pipeline archive reports C1, C2, end-to-end accuracy, and reward
summaries.

### Deployment sensitivity

The fixed population driving policy is scored under execution failures
and changes in latent road-grip prevalence. The
[deployment protocol](experiments/rebuttal/deployment_sensitivity_protocol.md)
defines the two expert reward comparisons. The output has four rows per
perturbation, including the same no-perturbation control in both groups.

The command writes `experiments/outputs/deployment_sensitivity.csv`.
Use `--output` to choose a different path and compare the result with the
[archived CSV](rebuttal_results/deployment_sensitivity.csv).

```bash
python experiments/rebuttal/deployment_sensitivity.py
```

### Finite-sample deployment checks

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
The [blinded driving protocol](experiments/rebuttal/blinded_driving_protocol.md)
gives the reference signatures and scoring rules. Compare the output with
the linked trial and summary CSVs in the experiment table.

```bash
python experiments/rebuttal/blinded_driving.py --out-dir experiments/outputs/blinded
```

The [hand-tabulated test](tests/test_independent_point_fixture.py) uses
probability and reward tables independent of the simulator for the natural
law and two intervened laws. The [feasibility tests](tests/test_camera_ready_capabilities.py)
cover correlated devices, positive support, pre-action read access, and C2
ties.

## Interpretation

In the population benchmark, `|K|` counts compatible edge sets and `|A|`
counts compatible value assignments for a fixed edge set. Point recovery
requires both counts to be one before policy construction. For the NDE bow,
the (W,T) signature retains multiple assignments and the (X,W,T) signature
identifies one for the supplied two-edge target. The full pipeline abstains
because C1 still has several compatible edge sets.

The simple strict-separation witness (gap .32) and its faithful
non-degenerate variant (gap .18896) are different SCMs. The
[non-degenerate witness check](experiments/module2_nondegenerate_witness.py)
verifies positivity and observed faithfulness for that specific SCM.

The sharpness claim for the bow LP is graph-relative: every feasible
eight-state point defines a canonical SCM on the single bow c-component.
The code does not infer graph sharpness merely from equality with a larger
outer relaxation.

A singleton CI family certifies intrinsic C1 only in the declared
candidate-wise regime-faithful class.  Without that assumption, it is the
unique faithful CI explanation and may not exclude an unfaithful numerical
alternative.

Theorem 14 assumes that X is observed and that the true model and expert
regime belong to the declared class. R1 and R2 are necessary for identifiable,
graph-uniform exact-regime replay. Reward-only imitation can hold when
these conditions fail. R1 and R2 suffice when the regime graph has no
directed path from X to Y and the imitator can execute some policy in the
allowed class. R1–R3 jointly suffice when the imitator can read the R3
context before choosing X and deploy the copying policy of Proposition 12.
The sufficiency statements allow a latent Y. The theorem leaves open
general R3 necessity for prescribed finite domains. A `c3_failure` leaves
policy existence open. The stored record
`rebuttal_results/additional/theorem_scope.json` and the script that writes
it call this theorem Theorem 15, its number in the reviewed version of the
paper, which also claimed that R3 is necessary.

Sample CI uses asymptotic G-squared tests and nominal Bonferroni thresholds.
The reported finite-sample error rates describe the evaluated settings.
The generic sample oracle raises `UntestableCIError` at zero usable degrees
of freedom. The count-based experiment code records a missing p-value,
which its global diagnosis uses to mark the candidate set as unknown.
An empty sample context can have positive population probability.

Driving tests recovery and replay. The expert reward falls within the
range [.20363275904, .35536901504] attainable by ordinary X-policies.
The original finite-sample script uses two CI tests to screen the fixed
X → W target and deploys only when C2 selects a value. It reports the gap
on replay deployments and the gap over all trials with BC on abstentions.

## Implementation

- **Edge-level ctf-Rand** (`ctf_intervention`) — each modified edge receives
  its own fixed value. Two edges from the same source can receive
  different values.
- **C1 edge-set diagnosis** (`diagnostic`) — interference-free single-edge
  tests give a fast path. For unresolved edges, the search compares the
  complete observed CI signature against the signatures of the remaining
  feasible edge sets. It reports pairwise interference components as a
  search diagnostic and verifies the unresolved candidates jointly.
- **C2 value recovery** (`regime_recovery`) — for fully observed Markovian
  directed acyclic graphs, the edge g-formula predicts a joint distribution
  for each assignment. The estimator retains assignments that match the
  observed expert joint within tolerance. Without the optional
  `expert_feasible_regime(edges, values)` check, the retained set can include
  values the expert cannot execute.
- **Natural direct effect (NDE) bounds** (`partial_id_nde`) — the eight-state
  linear program uses the full observed P(X,W) for the bow component
  (X,W₀,W₁). It combines the bounds with the identified outcome conditional
  P(T | X,W).
- **C3 policy construction** (`soft_policy`) — the policy samples X from
  the expert's conditional action distribution given an admissible context
  Z. The context is observed before X is chosen and contains only
  non-descendants of X in the regime graph, excluding X and Y. When no
  directed path from X to Y remains, the policy uses the expert's marginal
  distribution of X. The code fills zero-mass context rows uniformly and
  leaves positive rows unresolved when their mass is at or below the
  numerical tolerance.

The generic population pipeline (`exact_regime_pipeline`) checks C1, C2,
imitator replay feasibility, and C3 in that order. A `success` result means
the C1 and C2 candidate sets are singletons at the configured
[tolerances](#numerical-tolerances), with no unassessed C2 alternatives in
the analyzed class. It also means
the declared capabilities passed the replay checks and the C3 constructor
produced a policy. The synthetic structural causal model (SCM) generates
and scores the experiments. The estimator receives observed distributions
or samples, the graph, and the applicable capability declarations.

### Capability declarations and statuses

The fixed edge-value mapping evaluates each child mechanism once under the
specified inputs, which ensures conflict-freeness in this regime class.
`certify_agent_feasible_regime` checks Select, the required edge operations,
Read, and two conditions on the full assignment. `jointly_available(values)`
checks that all required operations can be used together. `joint_support(values)`
checks that the device draws jointly assign positive probability to the
requested inputs. The optional conflict-free callback handles additional
caller-supplied constraints.

If the joint device draw is independent of the unit's exogenous variables
and the requested tuple has positive probability, retaining units whose
draws on the selected edges equal that tuple reproduces the target regime
distribution. The synthetic point fixtures use independent full-support
devices. Enforcing the requested inputs on every incoming unit requires an
additional declared capability. C1 analyzes the supplied feasible edge
sets, or all candidate subsets if the caller supplies no restriction.

Declare `feasible_regime` to check the imitator's ability to replay the
recovered assignment. Once replay feasibility is confirmed, declare
`pre_action_readable` and `can_replace_mechanism` for policy deployment.

| Status | Meaning |
| --- | --- |
| `c1_no_candidate`, `c2_no_candidate` | No compatible candidate remains. |
| `c1_ambiguous`, `c2_ambiguous` | More than one compatible candidate remains. |
| `c1_unresolved` | A CI statement is undecided at the configured tolerances. |
| `c2_unsupported` | A candidate remains unassessed. For example, the edge g-formula needs a natural parent row whose probability is at or below the positivity tolerance (default `1e-12`). |
| `c2_unresolved` | The custom C2 scorer supplied neither a selected value nor a candidate list. |
| `imitator_feasibility_unchecked` | No `feasible_regime` check was provided. |
| `imitator_infeasible` | The imitator cannot execute the recovered assignment under the declared capabilities. |
| `policy_capabilities_unchecked` | The policy mechanism or its pre-action read capabilities are undeclared. |
| `policy_mechanism_unavailable` | The caller explicitly rules out replacing the decision mechanism. |
| `c3_failure` | The sufficient C3 construction could not produce a policy. |

### Numerical tolerances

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

The two tolerances differ in the small-mass example with P(A=1) = 1e-11,
P(B=1 | A=0) = .1, and P(B=1 | A=1) = .9. The products differ by about
8e-12 even though one is about nine times the other. An absolute-only
comparison would report independence and suggest a cut on the intact
A → B edge. The default oracle leaves the statement undecided. A smaller
`ci_atol` resolves it as a dependence. See the
[small-mass tests](tests/test_release_checks.py).

The oracle compares the products for equality within both tolerances.
The comparisons require accurate relative masses, with zero population
masses represented as zero. Rounding noise in small masses can leave a
CI statement undecided. In very rare conditioning strata, both products
can underflow to zero and hide a dependence.

C2 for fully observed Markovian graphs retains each assignment whose
predicted joint differs from the observed expert joint by at most
`distribution_tolerance` (default `1e-8`) in every cell. If several
assignments pass and all alternatives were assessed, C2 is ambiguous.

The population pipeline rejects laws with positive mass outside the declared
domains or with non-finite masses. Custom C2 assignments must use values in the
edge sources' declared domains. The NDE bow signatures require binary
`X`, `W` and `T` in both input laws.

The experiment scripts also use absolute tolerances for checks on fixed
models, for example 1e-9 in the driving experiment as stated in the paper.

## Reproducibility notes

### Random streams

The discrete driving and other count-based experiments use NumPy's
`Generator.multinomial`. In the release comparison, NumPy 2.0.2, 2.1.3,
2.2.6, 2.3.5, and 2.4.6 agreed on a probe of 900 samples. Both locked
environments reproduced the archived trial records, and some outcomes
changed with NumPy 2.5.5. This is why `requirements.txt` keeps NumPy below
2.5. NumPy 2.5.0 documents a correction that can change multinomial draws
for a fixed seed. [NumPy 2.5.0 release notes](https://numpy.org/doc/stable/release/2.5.0-notes.html#corrections-to-the-btpe-binomial-sampler)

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

The categorical and point-task archives also show small differences.
With four states per variable and n=10,000, C1 recovers the target in 194
of 200 trials compared with 195 in the archived run. The mean reward gap
changes in the fifth decimal in two point-task rows. Other archived counts
agree, including 197 follow-up driving deployments and the blinded-target
counts.

The [release regression](tests/test_release_checks.py) regenerates one of
the affected trials. With NumPy 2.5 or newer, it skips the comparison if
the regenerated trial differs from the archived record.

### Provenance

The archived rebuttal runs and the 37-test suite passed on a Linux CPU
worker with Python 3.12.3, NumPy 2.0.2, SciPy 1.13.1, and NetworkX 3.2.1.
The later follow-up runs used the Python 3.9.10 lock on arm64 macOS.

The first repository commit records the camera-ready code, whose
46-test suite and results were checked against the camera-ready archive.
The release verification used a later code snapshot with 57 tests.
The [verification record](archive_verification.json) lists the environments
and checks for each snapshot.

The release revisions cover the following changes.

- The population CI oracle leaves a statement undecided when it passes only
  the absolute tolerance, and the pipeline then returns `c1_unresolved`.
- The C1 oracle, the C2 routines and the bow bounds check declared domains
  and finite masses.
- `experiments/rebuttal/deployment_sensitivity.py` writes under
  `experiments/outputs/` by default.
- A Python 3.13 lock and release regression tests were added, and
  `requirements.txt` constrains NumPy below 2.5.
- References to the paper use the numbers of its final version: Theorem 14,
  Propositions 10 and 12, and Figure 4 in Section 5. Stored records keep the
  numbers they were written with.

The release verification ran 26 commands. The two POSIX timing scripts
were also checked with the Python 3.13 lock. The local C1 results matched
the archived trials outside the time columns, and each timed run ended
with its archived status.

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
  title     = {Causal Imitation Learning Under Realizable Counterfactual Actions},
  author    = {Kwon, Yeahoon and Choe, Yesong and Lee, Sanghack},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
