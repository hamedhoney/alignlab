# Context-Length Sensitivity Analysis

Benchmark: `ultrafeedback-clean-v1`

Evaluation examples: 500

Baseline length: 512 tokens

## Preference accuracy and efficiency

| Model | Tokens | Accuracy | Delta (pp) | Truncation | Pairs/s | Runtime ratio |
|---|---:|---:|---:|---:|---:|---:|
| base | 512 | 58.40% | +0.00 | 40.20% | 4.06 | 1.00x |
| sft | 512 | 59.00% | +0.00 | 40.20% | 2.99 | 1.00x |
| dpo | 512 | 59.00% | +0.00 | 40.20% | 2.98 | 1.00x |
| base | 1024 | 57.20% | -1.20 | 6.40% | 3.28 | 1.24x |
| sft | 1024 | 58.80% | -0.20 | 6.40% | 2.39 | 1.25x |
| dpo | 1024 | 58.80% | -0.20 | 6.40% | 2.39 | 1.25x |
| base | 2048 | 57.20% | -1.20 | 0.00% | 2.96 | 1.37x |
| sft | 2048 | 58.80% | -0.20 | 0.00% | 2.19 | 1.36x |
| dpo | 2048 | 58.60% | -0.40 | 0.00% | 2.21 | 1.35x |

## Truncation diagnostics

| Model | Tokens | Prompt | Chosen | Rejected |
|---|---:|---:|---:|---:|
| base | 512 | 20.00% | 24.80% | 17.60% |
| sft | 512 | 20.00% | 24.80% | 17.60% |
| dpo | 512 | 20.00% | 24.80% | 17.60% |
| base | 1024 | 5.80% | 1.20% | 0.00% |
| sft | 1024 | 5.80% | 1.20% | 0.00% |
| dpo | 1024 | 5.80% | 1.20% | 0.00% |
| base | 2048 | 0.00% | 0.00% | 0.00% |
| sft | 2048 | 0.00% | 0.00% | 0.00% |
| dpo | 2048 | 0.00% | 0.00% | 0.00% |

## Interpretation

All reports must share the same recorded benchmark, model fingerprints, and scoring protocol.

Accuracy changes reflect sensitivity to context length, not changes in training.

Runtime comparisons may be affected by GPU allocation and execution environment.

Untruncated subsets can differ across context lengths.
