# Five-model held-out evaluation

| Model | Accuracy | 95% CI |
|---|---:|---:|
| qwen3-base | 57.20% | 52.80% to 61.80% |
| sft-research | 60.00% | 55.60% to 64.20% |
| dpo-research-seed-42 | 59.60% | 55.20% to 64.00% |
| dpo-research-seed-123 | 59.60% | 55.20% to 64.00% |
| dpo-research-seed-456 | 60.40% | 56.20% to 64.60% |

| A | B | B minus A | Holm p |
|---|---|---:|---:|
| qwen3-base | sft-research | +2.80% | 1 |
| qwen3-base | dpo-research-seed-42 | +2.40% | 1 |
| qwen3-base | dpo-research-seed-123 | +2.40% | 1 |
| qwen3-base | dpo-research-seed-456 | +3.20% | 0.9703 |
| sft-research | dpo-research-seed-42 | -0.40% | 1 |
| sft-research | dpo-research-seed-123 | -0.40% | 1 |
| sft-research | dpo-research-seed-456 | +0.40% | 1 |
| dpo-research-seed-42 | dpo-research-seed-123 | +0.00% | 1 |
| dpo-research-seed-42 | dpo-research-seed-456 | +0.80% | 1 |
| dpo-research-seed-123 | dpo-research-seed-456 | +0.80% | 1 |

Conditional likelihood ranking, not human generation quality.
Intervals condition on trained adapters and assume independent benchmark pairs.
