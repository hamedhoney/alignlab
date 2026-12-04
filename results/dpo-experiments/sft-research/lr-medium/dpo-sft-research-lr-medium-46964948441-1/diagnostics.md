# AlignLab DPO Training Diagnostics

Run: `dpo-sft-research-lr-medium-46964948441-1`
Parent: `sft-research`
Trial: `lr-medium`

| Metric | Value |
|---|---:|
| Learning rate | 1.00e-05 |
| Beta | 0.100 |
| Training examples | 2,000 |
| Validation examples | 200 |
| Optimizer steps | 200 |
| Initial DPO loss | 0.693147 |
| Final DPO loss | 0.612871 |
| Reward accuracy | 70.50% |
| Reward margin | 0.274854 |
| Normalized margin | 2.748539 |
| Runtime (minutes) | 46.69 |
| Mean gradient norm | 11.911344 |
| Maximum gradient norm | 21.063345 |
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
