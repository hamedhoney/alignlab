# AlignLab SFT Experiment Comparison

| Profile | Examples | Steps | Validation loss | Accuracy | Runtime |
|---|---:|---:|---:|---:|---:|
| pilot | 2,000 | 250 | 1.2312 | 68.29% | 24.46 min |
| research | 10,000 | 1,250 | 1.1716 | 69.38% | 117.50 min |

## Limitations

- Validation datasets differ across profiles.
- Loss and token accuracy are descriptive, not a model ranking.
- Independent evaluation on a common held-out benchmark is required.
