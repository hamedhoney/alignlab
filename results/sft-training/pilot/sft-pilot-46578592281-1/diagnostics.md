# SFT Training Diagnostics

Experiment: `sft-pilot-46578592281-1`
Profile: `pilot`

| Metric | Value |
|---|---:|
| Training examples | 2,000 |
| Validation examples | 200 |
| Optimizer steps | 250 |
| Average training loss | 1.323116 |
| Final validation loss | 1.231151 |
| Best validation loss | 1.231151 |
| Token accuracy | 68.29% |
| Perplexity | 3.4252 |
| Runtime (minutes) | 24.46 |
| Samples per second | 1.363 |
| Initial FP16 scale | 128.0 |
| Final FP16 scale | 128.0 |

## Numerical stability

- Logged gradient observations: 25
- Minimum gradient norm: 0.500361
- Maximum gradient norm: 4.011314
- Mean gradient norm: 0.840785

## Warnings

- None detected in recorded metrics.

## Limitations

- Gradient diagnostics cover logged observations only.
- Loss-scale endpoints do not establish the full AMP history.
- First logged validation loss is not a pretraining baseline.
- Different validation splits cannot establish model ranking.
- Token accuracy does not measure instruction-following quality.
