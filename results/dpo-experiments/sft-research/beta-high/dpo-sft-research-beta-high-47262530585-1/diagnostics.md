# AlignLab DPO Training Diagnostics

Run: `dpo-sft-research-beta-high-47262530585-1`
Parent: `sft-research`
Trial: `beta-high`

| Metric | Value |
|---|---:|
| Learning rate | 1.00e-05 |
| Beta | 0.500 |
| Training examples | 2,000 |
| Validation examples | 200 |
| Optimizer steps | 200 |
| Initial DPO loss | 0.693147 |
| Final DPO loss | 0.613227 |
| Reward accuracy | 70.50% |
| Reward margin | 0.780184 |
| Normalized margin | 1.560369 |
| Runtime (minutes) | 47.66 |
| Mean gradient norm | 54.718636 |
| Maximum gradient norm | 114.235031 |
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
