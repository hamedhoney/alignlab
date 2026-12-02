# AlignLab Preference Error Analysis

Benchmark: `ultrafeedback-clean-v1`
Examples: 500

## Scoring methods

| Model | Mean-token accuracy | Total accuracy | Disagreement |
|---|---:|---:|---:|
| base | 58.40% | 45.40% | 45.00% |
| sft | 59.00% | 45.80% | 35.20% |
| dpo | 59.00% | 46.00% | 35.40% |

## Response-length preference

| Model | Mean-token shorter rate | Total shorter rate |
|---|---:|---:|
| base | 32.17% | 84.62% |
| sft | 41.26% | 82.28% |
| dpo | 41.26% | 82.52% |

## Accuracy by scored response length

| Model | Chosen shorter | Equal length | Chosen longer |
|---|---:|---:|---:|
| base | 40.23% | 49.30% | 73.33% |
| sft | 53.45% | 43.66% | 67.06% |
| dpo | 53.45% | 43.66% | 67.06% |

## Truncation sensitivity

| Model | Truncation rate | Truncated accuracy | Untruncated accuracy |
|---|---:|---:|---:|
| base | 40.20% | 62.19% | 55.85% |
| sft | 40.20% | 60.70% | 57.86% |
| dpo | 40.20% | 60.70% | 57.86% |

## Model improvements and regressions

| Comparison | Improvements | Regressions | Net change (pp) |
|---|---:|---:|---:|
| base_vs_sft | 34 | 31 | +0.60 |
| base_vs_dpo | 34 | 31 | +0.60 |
| sft_vs_dpo | 0 | 0 | +0.00 |

## Shared errors

- All models correct: 261
- All models incorrect: 174

## Limitations

- Length preference is descriptive, not causal evidence of bias.
- Preferred responses may systematically differ in length.
- Truncated and untruncated subsets differ in composition.
- Scoring-method p-values are exploratory and unadjusted.
- Correlation does not establish causation.
- Preference scoring does not measure open-ended generation quality.
- Hardest examples are ranked by average model scoring margin.
