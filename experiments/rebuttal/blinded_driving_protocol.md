# Blinded driving target audit

Fixed before simulation. Use the eight-variable driving SCM as published. Enroll 100 trials per true edge set (none, X to W, X to Y, both) at each of n = 1,000 and 20,000. Each installed input is fixed at 1. With master seed 20261202, shuffle the 400 assignments at each n; use independent RNG streams indexed by (master seed, n, shuffled trial index). Draw independent multinomial natural and expert samples of n units each from the exact observed laws. All trial IDs and all arms enter the denominators.

The estimator sees the counts, known graph and the four admissible sets. It never receives the generating arm or value. For each regime sample, use the original G-squared tests at .025 on V independent of W and X independent of Y given (R,T). In order (independent=yes/no), the graph signatures are (no,no) for no cut and Y-only, (yes,no) for W-only and (yes,yes) for both; (no,yes) has no match. A path from X through W,M to Y remains for either candidate without a W cut. With W cut, V is separated from W; X is separated from Y given (R,T) only if the direct channel is also cut. Check these two graphical predictions against exact observed laws in all four arms. Return the entire candidate family; an unusable test yields an unknown family. A correct or false commitment requires a singleton. Also report ambiguity, empty and untestable counts.

Score the existing restricted replay rule separately. Only a W-only singleton uses the two-sample, minimum-TV W value and the expert copying policy on (R,T). The original design used the lower binary value for an exact minimum tie. The camera-ready estimator abstains when the TV margin is at most 1e-12. There were no such ties in the 134 W-only singleton estimates across both sample sizes. Every other trial uses the expert-sample behavior clone on (R,T,V,P) with no override, including the both-cut singleton. Estimate all policy rows with .5 pseudocounts. This design does not supply a C2/C3 procedure for cutting the outcome input. Score mean absolute reward gap on all 400 trials and by true arm against that arm's expert population P(Y=1); compare all-trial BC on the same samples. Record wrong W replays, selected values, individual gaps and both test p-values. Estimate no performance across other graphs or installed values.

Run from the repository root with `python experiments/rebuttal/blinded_driving.py --out-dir experiments/outputs/blinded`. The output files are `blinded_driving_trials.csv` and `blinded_driving_summary.csv`. Compare them with the files of the same names in `rebuttal_results/`.

## Notes added with the public release

The protocol above is unchanged. These notes settle how five of its phrases are to be read.

- "For each regime sample": both G-squared tests use the expert sample only. The natural sample comes from the SCM with no edge cut. It enters C2 alone, where the natural and the expert sample together select the W value.
- "both test p-values": the two recorded p-values are those of the two tests on the expert sample.
- Ties: when the TV margin of a W-only singleton is at most 1e-12, the estimator abstains, and the trial is scored with the behavior clone on (R,T,V,P) fitted to the same expert sample. Taking the lower value on a tie belonged to the original design; the code does not do it. None of the 134 W-only singleton estimates had a tie, so the records are the same under both rules.
- "wrong W replays": counted only among the trials that replayed. A replay is wrong when the true target is not W-only or the selected value is not 1.
- Denominators: 400 trials at each sample size, 800 in total.
