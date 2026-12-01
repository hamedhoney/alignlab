# Paired Context-Length Sensitivity Analysis

Benchmark: `ultrafeedback-clean-v1`

Evaluation pairs: 500

Bootstrap iterations: 5000

## Context-length comparisons

| Model | Reference | Candidate | Delta (pp) | 95% CI (pp) | Improved | Worsened | Adjusted p |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 512 | 1024 | -1.20 | -2.80 to +0.40 | 5 | 11 | 1.0000 |
| sft | 512 | 1024 | -0.20 | -1.60 to +1.40 | 7 | 8 | 1.0000 |
| dpo | 512 | 1024 | -0.20 | -1.60 to +1.40 | 7 | 8 | 1.0000 |
| base | 512 | 2048 | -1.20 | -2.80 to +0.40 | 5 | 11 | 1.0000 |
| sft | 512 | 2048 | -0.20 | -1.80 to +1.40 | 8 | 9 | 1.0000 |
| dpo | 512 | 2048 | -0.40 | -2.00 to +1.20 | 7 | 9 | 1.0000 |
| base | 1024 | 2048 | +0.00 | -0.60 to +0.60 | 1 | 1 | 1.0000 |
| sft | 1024 | 2048 | +0.00 | -0.60 to +0.60 | 1 | 1 | 1.0000 |
| dpo | 1024 | 2048 | -0.20 | -0.60 to +0.00 | 0 | 1 | 1.0000 |

## Prediction stability

| Model | Reference | Candidate | Flip rate | Agreement | Pearson r | Spearman rho |
|---|---:|---:|---:|---:|---:|---:|
| base | 512 | 1024 | 3.20% | 96.80% | 0.9211 | 0.9701 |
| sft | 512 | 1024 | 3.00% | 97.00% | 0.8590 | 0.9617 |
| dpo | 512 | 1024 | 3.00% | 97.00% | 0.8561 | 0.9614 |
| base | 512 | 2048 | 3.20% | 96.80% | 0.9235 | 0.9646 |
| sft | 512 | 2048 | 3.40% | 96.60% | 0.8583 | 0.9584 |
| dpo | 512 | 2048 | 3.20% | 96.80% | 0.8554 | 0.9581 |
| base | 1024 | 2048 | 0.40% | 99.60% | 0.9980 | 0.9921 |
| sft | 1024 | 2048 | 0.40% | 99.60% | 0.9986 | 0.9963 |
| dpo | 1024 | 2048 | 0.20% | 99.80% | 0.9987 | 0.9963 |

## Truncation subgroup analysis

| Model | Reference | Candidate | Subgroup | N | Reference accuracy | Candidate accuracy |
|---|---:|---:|---|---:|---:|---:|
| base | 512 | 1024 | never_truncated | 299 | 55.85% | 55.85% |
| base | 512 | 1024 | truncation_resolved | 169 | 62.13% | 59.17% |
| base | 512 | 1024 | still_truncated | 32 | 62.50% | 59.38% |
| base | 512 | 1024 | newly_truncated | 0 | N/A | N/A |
| sft | 512 | 1024 | never_truncated | 299 | 57.86% | 57.86% |
| sft | 512 | 1024 | truncation_resolved | 169 | 60.95% | 60.36% |
| sft | 512 | 1024 | still_truncated | 32 | 59.38% | 59.38% |
| sft | 512 | 1024 | newly_truncated | 0 | N/A | N/A |
| dpo | 512 | 1024 | never_truncated | 299 | 57.86% | 57.86% |
| dpo | 512 | 1024 | truncation_resolved | 169 | 60.95% | 60.36% |
| dpo | 512 | 1024 | still_truncated | 32 | 59.38% | 59.38% |
| dpo | 512 | 1024 | newly_truncated | 0 | N/A | N/A |
| base | 512 | 2048 | never_truncated | 299 | 55.85% | 55.85% |
| base | 512 | 2048 | truncation_resolved | 201 | 62.19% | 59.20% |
| base | 512 | 2048 | still_truncated | 0 | N/A | N/A |
| base | 512 | 2048 | newly_truncated | 0 | N/A | N/A |
| sft | 512 | 2048 | never_truncated | 299 | 57.86% | 57.86% |
| sft | 512 | 2048 | truncation_resolved | 201 | 60.70% | 60.20% |
| sft | 512 | 2048 | still_truncated | 0 | N/A | N/A |
| sft | 512 | 2048 | newly_truncated | 0 | N/A | N/A |
| dpo | 512 | 2048 | never_truncated | 299 | 57.86% | 57.86% |
| dpo | 512 | 2048 | truncation_resolved | 201 | 60.70% | 59.70% |
| dpo | 512 | 2048 | still_truncated | 0 | N/A | N/A |
| dpo | 512 | 2048 | newly_truncated | 0 | N/A | N/A |
| base | 1024 | 2048 | never_truncated | 468 | 57.05% | 57.05% |
| base | 1024 | 2048 | truncation_resolved | 32 | 59.38% | 59.38% |
| base | 1024 | 2048 | still_truncated | 0 | N/A | N/A |
| base | 1024 | 2048 | newly_truncated | 0 | N/A | N/A |
| sft | 1024 | 2048 | never_truncated | 468 | 58.76% | 58.76% |
| sft | 1024 | 2048 | truncation_resolved | 32 | 59.38% | 59.38% |
| sft | 1024 | 2048 | still_truncated | 0 | N/A | N/A |
| sft | 1024 | 2048 | newly_truncated | 0 | N/A | N/A |
| dpo | 1024 | 2048 | never_truncated | 468 | 58.76% | 58.76% |
| dpo | 1024 | 2048 | truncation_resolved | 32 | 59.38% | 56.25% |
| dpo | 1024 | 2048 | still_truncated | 0 | N/A | N/A |
| dpo | 1024 | 2048 | newly_truncated | 0 | N/A | N/A |

## Model comparisons at 2048 tokens

| Reference | Candidate | Delta (pp) | 95% CI (pp) | Improved | Worsened | Adjusted p |
|---|---|---:|---:|---:|---:|---:|
| base | sft | +1.60 | -1.60 to +4.80 | 36 | 28 | 1.0000 |
| base | dpo | +1.40 | -1.80 to +4.60 | 35 | 28 | 1.0000 |
| sft | dpo | -0.20 | -0.60 to +0.00 | 0 | 1 | 1.0000 |

## Statistical methodology

- Exact two-sided McNemar tests.
- Paired percentile bootstrap confidence intervals.
- Holm correction within each comparison family.
- Confidence intervals are not multiplicity-adjusted.
- Truncation subgroup comparisons are descriptive.
- Correlations are descriptive measures of margin stability.
- Nonsignificant results do not establish equivalence.
- Pairing uses evaluation indices and shared selection identity.

## Source artifacts

- `results/three-way/evaluation-46555343208-attempt-1/three_way_comparison.json` — SHA-256: `5f479695ad09316f4dd2152c67f0130a93e3463862a4bfcf32f955569b25d308`
- `results/context-sensitivity/context-1024/context-1024-46558620133-1/three_way_comparison.json` — SHA-256: `d0b3b542e90b50062b8bc825c5adc908ee4da18abf584e206b5764a48f0fe47d`
- `results/context-sensitivity/context-2048/context-2048-46560760645-1/three_way_comparison.json` — SHA-256: `7c4926a6a62d6262fdd5cf7a5f8b02f7d4b6c92cf8d59239b190b5173a4f485d`
