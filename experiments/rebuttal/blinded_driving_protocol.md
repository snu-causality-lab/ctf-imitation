# Blinded driving target experiment

This page restates the protocol that was fixed before the simulation runs.
The original text, with the notes added at the public release, is kept
unchanged in [blinded_driving_protocol_original.md](blinded_driving_protocol_original.md).
Where the two differ, the original text is the prespecified protocol.

## Prespecified design

Use the [eight-variable driving model](../module2_driving.py) with four
true target sets: no overridden edge, X → W only, X → Y only, and both
edges. The expert sends a fixed value of 1 along each overridden edge.
For each target set, run 100 trials at each sample size, n=1,000 and
n=20,000. Each trial draws n observations from the natural law and
independently draws n from the expert regime, using multinomial counts.

The implementation shuffles the 400 target assignments at each n with
`default_rng([20261202, n, 0])` and draws counts for zero-based trial
`index` with `default_rng([20261202, n, index + 1])`. All trials contribute
to the results. The estimator receives the graph, candidate target sets,
and sample counts. The generating target and injected value are available
for scoring.

## Target diagnosis

Apply two G-squared tests to the expert sample, each at the nominal
threshold .025. The first tests the marginal independence of V and W.
The second tests the independence of X and Y given (R,T). For signature
matching, record independence when the p-value is at least .025. Before
running the trials, verify the four reference signatures against their
exact observed laws.

| True target set | V and W independent | X and Y independent given (R,T) |
| --- | --- | --- |
| No override | No | No |
| X → W only | Yes | No |
| X → Y only | No | No |
| Both edges | Yes | Yes |

When the X → W input is intact, the path from X through W and M to Y
remains. Overriding X → W separates V and W. X and Y are separated given
(R,T) when both inputs are overridden.

Return all candidate target sets whose predicted signature matches the
test decisions. Label the result as singleton, ambiguous, empty, or
untestable. An untestable result means that a test decision is unavailable.
A singleton diagnosis is scored as correct or false by comparing its sole
candidate with the generating target. Record both expert-sample p-values.

## Replay and scoring

Attempt replay only for a singleton X → W diagnosis. Estimate the injected
value by minimizing conditional total variation (TV) distance using the
natural and expert samples. The prespecified rule picked the lower binary
value when the distances were exactly equal. The camera-ready implementation
abstains when the absolute difference between the distances is at most
1e-12. All 134 trials with a singleton X → W diagnosis cleared that margin
in the archived runs.

On a replay deployment, copy the expert's conditional action distribution
given (R,T) and install the selected X → W input. On every other trial,
use behavior cloning on (R,T,V,P) without an override. This includes a
singleton diagnosis of both edges. The experiment only supplies a
value-selection and replay procedure for the X → W input. Add 0.5 to each
action count in both replay and behavior-cloning policy rows. The code
also adds 0.5 to each outcome count in the conditional distributions used
for C2. This is an implementation detail: the original protocol states the
pseudocount for the policy rows only.

Score mean absolute reward gaps against the true target's expert
population P(Y=1), overall and by true target at each sample size. Compare
with behavior cloning on the same expert samples. Record a wrong replay
when replay is deployed and either the true target differs from X → W
only or the selected value differs from 1. The trial CSV also records
selected values and individual reward gaps. These scores describe the
specified graph and injected values.

## Reproduce the results

Run from the repository root.

```bash
python experiments/rebuttal/blinded_driving.py --out-dir experiments/outputs/blinded
```

Compare the generated files with the archived
[trial CSV](../../rebuttal_results/blinded_driving_trials.csv) and
[summary CSV](../../rebuttal_results/blinded_driving_summary.csv).
There are 400 trials per sample size and 800 in total.
