# AlignLab: CPU-only paired evaluation analysis

Source run: `46297666745-1`; examples: 500

| Model | Correct | Accuracy | Wilson 95% CI | Mean margin |
|---|---:|---:|---:|---:|
| base | 293/500 | 58.6% | [54.2%, 62.8%] | 0.5478 |
| sft | 285/500 | 57.0% | [52.6%, 61.3%] | 0.2974 |
| dpo | 285/500 | 57.0% | [52.6%, 61.3%] | 0.2954 |

| Comparison | Accuracy delta | 95% bootstrap CI | McNemar p |
|---|---:|---:|---:|
| sft_minus_base | -1.6% | [-5.0%, +1.8%] | 0.4282 |
| dpo_minus_base | -1.6% | [-5.0%, +1.8%] | 0.4282 |
| dpo_minus_sft | +0.0% | [+0.0%, +0.0%] | 1.0000 |

## Limitations

- Teacher-forced, length-normalized preference ranking is not a generation win rate.
- Intervals assume sampled examples are independent; repeated prompts may violate this.
- Comparisons are exploratory; no multiple-comparison correction is applied.
- The official test split should not be used for hyperparameter selection.
