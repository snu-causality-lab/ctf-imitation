# Driving deployment sensitivity protocol

Use the binary driving SCM in `experiments/module2_driving.py` and its published root/noise probabilities. All evaluations are population expectations. Freeze the C3 policy estimated from the demonstration regime's exact observed joint, assigning X from its conditional law given (R,T) with fresh randomness. The expert uses its original X mechanism and requests a fixed 1 on X -> W. Hold the target and the policy fixed; do not repeat C1/C2 or refit at deployment.

- To examine execution errors, use the demonstration population and fail to install the requested override independently on a fraction 0, 0.05, 0.10, or 0.20 of units. When installation fails, W reads the learner's chosen X. The learner still deploys the frozen policy, with no abstention or fallback. The comparison expert always executes perfectly.
- To examine a change of deployment population, execute perfectly and move the independent latent grip prevalence P(U_WY=1) from 0.37 to 0.42, 0.47, or 0.57; retain 0.37 as the control. Keep every other noise distribution and structural function fixed. Do not combine these shifts with execution failures.
- Score the learner's marginal P(Y=1) against the fixed demonstration expert reward. Separately score against a perfect-execution expert evaluated in the same deployment population. Report both expert rates, the learner rate, and both absolute gaps. The two comparisons answer distinct questions when the population changes.
- Cross-check the packaged SCM/evaluator against separate exact rational summation over all 512 exogenous configurations. Use exact equality for structural identities and a numerical tolerance of 1e-12 for the floating-point engine. As there is no sampling, sampling intervals are inapplicable. These checks describe one stress setting, not recovery under noisy training observations or general performance under drift.

Run from the repository root:

```
python experiments/rebuttal/deployment_sensitivity.py
```

The script writes `experiments/outputs/deployment_sensitivity.csv`; `--output` selects another file. Compare the result with the stored `rebuttal_results/deployment_sensitivity.csv`, which a rerun does not touch. The separate exact rational summation named in the last item is the function `exact_rewards` of the same script.
