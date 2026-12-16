# Driving deployment sensitivity

## Fixed policy

Use the [binary driving model](../module2_driving.py) with its published
root and noise probabilities. Construct the C3 policy from the exact
expert-regime distribution of X given (R,T). At deployment, the imitator
samples X from this policy using fresh randomness. The expert uses its
original X mechanism and requests a fixed value of 1 on X → W.
Use the same policy and requested override throughout.

## Deployment perturbations

- **Execution failure.** Keep the original population. During deployment,
  the imitator's X → W override fails independently for each unit with
  probability 0, 0.05, 0.10, or 0.20. On failure, W receives the action
  sampled from the imitator's fixed policy.
- **Population shift.** With perfect execution, set the prevalence
  P(U_WY=1) of the latent road-grip variable to 0.37, 0.42, 0.47, or 0.57.
  Keep the other noise distributions and all structural functions fixed.
  The two groups share the control with zero failure and prevalence 0.37.

## Reward comparisons

Compute the deployed policy's population P(Y=1) and its absolute gap
from each of two expert rewards. The **demonstration expert** always
executes the override in the original population. The **deployment
expert** always executes it in the population where the imitator is
evaluated. The comparisons coincide in the execution-failure group
because the population is fixed.

The script checks the floating-point SCM evaluator against a separate
exact rational calculation over all 512 exogenous configurations
(`exact_rewards`). It uses a tolerance of 1e-12 for this comparison and
checks the no-perturbation reward identities in exact arithmetic. The
scores are population expectations for a fixed graph and policy.

## Reproduce the results

Run from the repository root.

```bash
python experiments/rebuttal/deployment_sensitivity.py
```

The default output is `experiments/outputs/deployment_sensitivity.csv`.
Use `--output` to choose a path and compare the result with the
[archived CSV](../../rebuttal_results/deployment_sensitivity.csv).
