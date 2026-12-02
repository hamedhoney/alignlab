# AlignLab Statistical Evaluation

Benchmark: `ultrafeedback-clean-v1`
Evaluation examples: 500

## Model accuracy

| Model | Correct | Accuracy | Wilson confidence interval |
|---|---:|---:|---:|
| base | 292 | 58.40% | 54.03% to 62.64% |
| sft | 295 | 59.00% | 54.64% to 63.23% |
| dpo | 295 | 59.00% | 54.64% to 63.23% |

## Paired comparisons

| Comparison | Difference (pp) | Bootstrap CI (pp) | Raw p | Holm p | Significant |
|---|---:|---:|---:|---:|---|
| base_vs_sft | +0.60 | -2.60 to +3.80 | 0.804317 | 1.000000 | False |
| base_vs_dpo | +0.60 | -2.60 to +3.80 | 0.804317 | 1.000000 | False |
| sft_vs_dpo | +0.00 | +0.00 to +0.00 | 1.000000 | 1.000000 | False |

## Discordant pairs

| Comparison | Both correct | First only | Second only | Both incorrect |
|---|---:|---:|---:|---:|
| base_vs_sft | 261 | 31 | 34 | 174 |
| base_vs_dpo | 261 | 31 | 34 | 174 |
| sft_vs_dpo | 295 | 0 | 0 | 205 |

## Limitations

- Confidence intervals assume independent evaluation pairs.
- Bootstrap intervals are marginal, not simultaneous intervals.
- Holm correction controls family-wise error across the three tests.
- Statistical nonsignificance does not establish equivalence.
- Evaluation uncertainty does not measure training-seed variability.
- Preference accuracy does not establish general generation quality.
- Pair identity relies on the verified upstream evaluation report.
