# SFT Training Diagnostics

Experiment: `sft-research-46776348936-1`
Profile: `research`

| Metric | Value |
|---|---:|
| Training examples | 10,000 |
| Validation examples | 500 |
| Optimizer steps | 1,250 |
| Average training loss | 1.226756 |
| Final validation loss | 1.171600 |
| Best validation loss | 1.171600 |
| Token accuracy | 69.38% |
| Perplexity | 3.2272 |
| Runtime (minutes) | 117.50 |
| Samples per second | 1.418 |
| Initial FP16 scale | 128.0 |
| Final FP16 scale | 128.0 |

## Numerical stability

- Logged gradient observations: 50
- Minimum gradient norm: 0.446134
- Maximum gradient norm: 1.651049
- Mean gradient norm: 0.669129

## Warnings

- None detected in recorded metrics.

## Limitations

- Gradient diagnostics cover logged observations only.
- Loss-scale endpoints do not establish the full AMP history.
- First logged validation loss is not a pretraining baseline.
- Different validation splits cannot establish model ranking.
- Token accuracy does not measure instruction-following quality.
