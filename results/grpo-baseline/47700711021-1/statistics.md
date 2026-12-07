# GRPO reasoning baseline

| Model | Greedy | Pass@1 | Pass@4 | Mixed |
|---|---:|---:|---:|---:|
| qwen3-base | 48.00% | 51.50% | 76.50% | 48.50% |
| sft-research | 22.00% | 22.12% | 56.00% | 55.50% |
| dpo-research-seed-42 | 24.00% | 26.62% | 63.00% | 61.00% |
| dpo-research-seed-123 | 26.00% | 28.25% | 63.00% | 62.00% |
| dpo-research-seed-456 | 22.50% | 24.62% | 60.50% | 59.00% |

| A | B | Greedy difference | Holm p |
|---|---|---:|---:|
| qwen3-base | sft-research | -26.00 pp | 3.137e-08 |
| qwen3-base | dpo-research-seed-42 | -24.00 pp | 2.999e-07 |
| qwen3-base | dpo-research-seed-123 | -22.00 pp | 5.7e-06 |
| qwen3-base | dpo-research-seed-456 | -25.50 pp | 4.675e-08 |
| sft-research | dpo-research-seed-42 | +2.00 pp | 1 |
| sft-research | dpo-research-seed-123 | +4.00 pp | 0.5775 |
| sft-research | dpo-research-seed-456 | +0.50 pp | 1 |
| dpo-research-seed-42 | dpo-research-seed-123 | +2.00 pp | 1 |
| dpo-research-seed-42 | dpo-research-seed-456 | -1.50 pp | 1 |
| dpo-research-seed-123 | dpo-research-seed-456 | -3.50 pp | 0.5923 |

Validation only; bootstrap resamples problems, not completions.
Sampled comparisons are descriptive bootstrap intervals, not adjusted tests.
Official test reserved. No additional GPU inference.
