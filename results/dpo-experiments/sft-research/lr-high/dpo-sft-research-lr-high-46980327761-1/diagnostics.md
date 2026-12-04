# AlignLab DPO Training Diagnostics

Run: `dpo-sft-research-lr-high-46980327761-1`
Parent: `sft-research`
Trial: `lr-high`

| Metric | Value |
|---|---:|
| Learning rate | 2.00e-05 |
| Beta | 0.100 |
| Training examples | 2,000 |
| Validation examples | 200 |
| Optimizer steps | 200 |
| Initial DPO loss | 0.693147 |
| Final DPO loss | 0.601591 |
| Reward accuracy | 71.50% |
| Reward margin | 0.442566 |
| Normalized margin | 4.425656 |
| Runtime (minutes) | 46.04 |
| Mean gradient norm | 11.781681 |
| Maximum gradient norm | 22.372183 |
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
