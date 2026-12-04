# AlignLab DPO Training Diagnostics

Run: `dpo-sft-research-beta-medium-47255880072-1`
Parent: `sft-research`
Trial: `beta-medium`

| Metric | Value |
|---|---:|
| Learning rate | 1.00e-05 |
| Beta | 0.200 |
| Training examples | 2,000 |
| Validation examples | 200 |
| Optimizer steps | 200 |
| Initial DPO loss | 0.693147 |
| Final DPO loss | 0.599550 |
| Reward accuracy | 70.50% |
| Reward margin | 0.457366 |
| Normalized margin | 2.286831 |
| Runtime (minutes) | 41.11 |
| Mean gradient norm | 22.737080 |
| Maximum gradient norm | 44.198986 |
| Initial FP16 scale | 128.0 |
| Final FP16 scale | 128.0 |

## Runtime audit

- Policy updated: True
- Reference unchanged: True
- Training audit passed: True

## Warnings

- None detected in recorded metrics.

## Limitations

- Reward accuracy is relative to the reference policy.
- Raw DPO losses are not comparable across beta values.
- Normalized margins require identical scoring protocols.
- Logged gradients do not represent every optimizer step.
- Validation metrics do not establish held-out benchmark quality.
- Model weights and standalone audit files require separate verification.
