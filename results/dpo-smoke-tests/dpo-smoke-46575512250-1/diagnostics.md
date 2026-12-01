# DPO Training Diagnostics

- Runtime audit: **PASS**
- Optimizer steps: 20

## Runtime checks

| Check | Status |
|---|---|
| initialization | PASS |
| trainability | PASS |
| optimizer | PASS |
| reference | PASS |
| gradients | PASS |
| policy_updated | PASS |
| reference_unchanged | PASS |

## Learning curves

![DPO learning curves](learning_curves.svg)

## Metric summaries

| Metric | Initial | Final | Change | Observations |
|---|---:|---:|---:|---:|
| loss | 0.6931 | 0.6807 | -0.0124 | 20 |
| eval_loss | 0.691912 | 0.686264 | -0.00564831 | 4 |
| learning_rate | 5e-06 | 2.5e-07 | -4.75e-06 | 20 |
| grad_norm | 19.8816 | 12.3771 | -7.50454 | 20 |
| rewards/chosen | 0 | -0.0090847 | -0.0090847 | 20 |
| rewards/rejected | 0 | -0.0342201 | -0.0342201 | 20 |
| rewards/margins | 0 | 0.0251354 | 0.0251354 | 20 |
| rewards/accuracies | 0 | 0.75 | 0.75 | 20 |
| logps/chosen | -585.067 | -268.992 | 316.075 | 20 |
| logps/rejected | -607.747 | -251.511 | 356.236 | 20 |
| eval_rewards/chosen | 0.0100059 | 0.00605039 | -0.00395552 | 4 |
| eval_rewards/rejected | 0.00731142 | -0.00815835 | -0.0154698 | 4 |
| eval_rewards/margins | 0.00269449 | 0.0142087 | 0.0115142 | 4 |
| eval_rewards/accuracies | 0.59375 | 0.5625 | -0.03125 | 4 |
| eval_logps/chosen | -277.408 | -277.448 | -0.0395508 | 4 |
| eval_logps/rejected | -314.919 | -315.074 | -0.154694 | 4 |

## Gradient diagnostics

| Metric | Value |
|---|---:|
| recorded_steps | 20 |
| minimum_norm | 0.9999998064669017 |
| maximum_norm | 1.000000018379418 |
| mean_norm | 0.999999905158726 |
| median_norm | 0.9999999108362636 |
| zero_gradient_steps | [] |
| nonfinite_gradient_steps | [] |
| failed_steps | [] |
| passed | True |

## Adapter parameter updates

| Metric | Policy | Reference |
|---|---:|---:|
| changed_elements | 1.74324e+07 | 0 |
| changed_fraction | 0.999991 | 0 |
| update_l2_norm | 0.0757039 | 0 |
| relative_update_norm | 0.0023153 | 0 |
| maximum_absolute_update | 0.00349841 | 0 |

## Diagnostic warnings

No diagnostic warnings were generated.

## Interpretation

Logged initial values may occur after optimization begins.
Diagnostic warnings are heuristic, not statistical tests.
Implicit reward accuracy is not held-out preference accuracy.
Successful optimization does not establish improved generation quality.

## Source artifact

- File: `training_audit.json`
- SHA-256: `a214c8282e5aa4ca233994f13a3647f3910d51d9c654adeef062d863e1ade390`
