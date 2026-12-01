# AlignLab Benchmark Leaderboard

Automatically generated from the latest evaluation report.

- Evaluation run: `46555343208-1`
- Dataset: `trl-lib/ultrafeedback_binarized`
- Evaluation examples: 500
- Evaluation schema: 3
- Model lineage: `legacy_unverified`

## Preference ranking

| Rank | Model | Accuracy | 95% CI | Mean margin |
|---:|---|---:|---:|---:|
| 1 | AlignLab SFT | 59.00% | 54.64%–63.23% | 0.3590 |
| 1 | AlignLab DPO | 59.00% | 54.64%–63.23% | 0.3581 |
| 3 | Qwen3-1.7B Base | 58.40% | 54.03%–62.64% | 0.6171 |

## Paired statistical comparisons

| Reference | Candidate | Delta (pp) | 95% CI (pp) | Adjusted p |
|---|---|---:|---:|---:|
| base | sft | +0.60 | -2.60 to +3.80 | 1.0000 |
| base | dpo | +0.60 | -2.60 to +3.80 | 1.0000 |
| sft | dpo | +0.00 | +0.00 to +0.00 | 1.0000 |

Accuracy intervals use the Wilson method.
Paired differences use percentile bootstrap intervals.
McNemar p-values are adjusted using Holm correction.

## Preference-margin distributions

![Preference margins](preference_margins.svg)

## Truncation diagnostics

| Model | Truncated | Untruncated N | Clean accuracy |
|---|---:|---:|---:|
| AlignLab SFT | 40.20% | 299 | 57.86% |
| AlignLab DPO | 40.20% | 299 | 57.86% |
| Qwen3-1.7B Base | 40.20% | 299 | 55.85% |

## Interpretation

Preference accuracy measures whether the chosen response receives a higher likelihood score than the rejected response.

These results do not independently establish generation quality, reasoning ability, or safety.

A nonsignificant difference does not establish equivalence.

Results from different evaluation protocols should not be compared without controlling for protocol changes.

## Source artifact

- Report: `results/three-way/evaluation-46555343208-attempt-1/three_way_comparison.json`
- SHA-256: `5f479695ad09316f4dd2152c67f0130a93e3463862a4bfcf32f955569b25d308`
