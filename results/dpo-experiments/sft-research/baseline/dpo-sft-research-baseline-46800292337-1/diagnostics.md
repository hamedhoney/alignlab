# AlignLab DPO Training Diagnostics

Run: `dpo-sft-research-baseline-46800292337-1`
Parent: `sft-research`
Trial: `baseline`

| Metric | Value |
|---|---:|
| Learning rate | 5.00e-06 |
| Beta | 0.100 |
| Training examples | 2,000 |
| Validation examples | 200 |
| Optimizer steps | 200 |
| Initial DPO loss | 0.693147 |
| Final DPO loss | 0.635021 |
| Reward accuracy | 72.50% |
| Reward margin | 0.157079 |
| Normalized margin | 1.570789 |
| Runtime (minutes) | 44.85 |
| Mean gradient norm | 12.253405 |
| Maximum gradient norm | 19.781599 |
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
