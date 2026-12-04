# AlignLab DPO Hyperparameter Comparison

Parent: `sft-research`
Completed trials: 6
Sweep complete: True

| Rank | Trial | LR | Beta | Accuracy | Normalized margin | Runtime |
|---:|---|---:|---:|---:|---:|---:|
| 1 | baseline | 5.0e-06 | 0.10 | 72.50% | 1.5708 | 44.85 min |
| 2 | lr-high | 2.0e-05 | 0.10 | 71.50% | 4.4257 | 46.04 min |
| 3 | beta-low | 1.0e-05 | 0.05 | 71.00% | 3.0428 | 47.13 min |
| 4 | lr-medium | 1.0e-05 | 0.10 | 70.50% | 2.7485 | 46.69 min |
| 5 | beta-medium | 1.0e-05 | 0.20 | 70.50% | 2.2868 | 41.11 min |
| 6 | beta-high | 1.0e-05 | 0.50 | 70.50% | 1.5604 | 47.66 min |

## Selection

- Provisional best: baseline
- Selected trial: baseline
- Held-out benchmark used: No

## Pareto-optimal trials

- baseline
- beta-medium
- lr-high

## Limitations

- Ranking is descriptive and does not establish significance.
- Single-seed trials do not measure training variability.
- Reward accuracy is relative to the reference policy.
- Normalized margins require identical scoring protocols.
- Runtime comparisons depend on comparable hardware.
- Exact parent identity requires upstream artifact verification.
- Final model quality requires independent held-out evaluation.
