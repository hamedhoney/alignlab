# AlignLab DPO Training Diagnostics

Run: `dpo-sft-research-beta-low-47245170372-1`
Parent: `sft-research`
Trial: `beta-low`

| Metric | Value |
|---|---:|
| Learning rate | 1.00e-05 |
| Beta | 0.050 |
| Training examples | 2,000 |
| Validation examples | 200 |
| Optimizer steps | 200 |
| Initial DPO loss | 0.693147 |
| Final DPO loss | 0.636688 |
| Reward accuracy | 71.00% |
| Reward margin | 0.152138 |
| Normalized margin | 3.042766 |
| Runtime (minutes) | 47.13 |
| Mean gradient norm | 6.228486 |
| Maximum gradient norm | 9.815451 |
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
