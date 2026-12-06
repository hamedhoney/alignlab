# AlignLab DPO Training Diagnostics

Run: `dpo-sft-research-seed-123-47589214917-1`
Parent: `sft-research`
Trial: `seed-123`

| Metric | Value |
|---|---:|
| Learning rate | 5.00e-06 |
| Beta | 0.100 |
| Training examples | 2,000 |
| Validation examples | 200 |
| Optimizer steps | 200 |
| Initial DPO loss | 0.693147 |
| Final DPO loss | 0.630993 |
| Reward accuracy | 72.00% |
| Reward margin | 0.160630 |
| Normalized margin | 1.606296 |
| Runtime (minutes) | 47.89 |
| Mean gradient norm | 13.353339 |
| Maximum gradient norm | 23.638685 |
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
