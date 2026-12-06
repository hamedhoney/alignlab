# AlignLab DPO Training Diagnostics

Run: `dpo-sft-research-extended-47572243015-1`
Parent: `sft-research`
Trial: `extended`

| Metric | Value |
|---|---:|
| Learning rate | 5.00e-06 |
| Beta | 0.100 |
| Training examples | 2,000 |
| Validation examples | 200 |
| Optimizer steps | 500 |
| Initial DPO loss | 0.693147 |
| Final DPO loss | 0.604011 |
| Reward accuracy | 70.00% |
| Reward margin | 0.298155 |
| Normalized margin | 2.981551 |
| Runtime (minutes) | 114.39 |
| Mean gradient norm | 12.458631 |
| Maximum gradient norm | 21.490175 |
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
