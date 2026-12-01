# AlignLab Benchmark Leaderboard

Automatically generated from the latest evaluation report.

- Evaluation run: `46297666745-1`
- Dataset: `trl-lib/ultrafeedback_binarized`
- Evaluation examples: 500
- Evaluation schema: 2
- Model lineage: `not_recorded`

## Preference ranking

| Rank | Model | Accuracy | 95% CI | Mean margin |
|---:|---|---:|---:|---:|
| 1 | Qwen3-1.7B Base | 58.60% | 54.23%–62.84% | 0.5478 |
| 2 | AlignLab SFT | 57.00% | 52.62%–61.27% | 0.2974 |
| 2 | AlignLab DPO | 57.00% | 52.62%–61.27% | 0.2954 |

## Paired statistical comparisons

| Reference | Candidate | Delta (pp) | 95% CI (pp) | Adjusted p |
|---|---|---:|---:|---:|
| base | sft | -1.60 | -5.00 to +1.80 | 1.0000 |
| base | dpo | -1.60 | -5.00 to +1.80 | 1.0000 |
| sft | dpo | +0.00 | +0.00 to +0.00 | 1.0000 |

Accuracy intervals use the Wilson method.
Paired differences use percentile bootstrap intervals.
McNemar p-values are adjusted using Holm correction.

## Preference-margin distributions

![Preference margins](preference_margins.svg)

## Truncation diagnostics

| Model | Truncated | Untruncated N | Clean accuracy |
|---|---:|---:|---:|
| Qwen3-1.7B Base | N/A | N/A | N/A |
| AlignLab SFT | N/A | N/A | N/A |
| AlignLab DPO | N/A | N/A | N/A |

## Interpretation

Preference accuracy measures whether the chosen response receives a higher likelihood score than the rejected response.

These results do not independently establish generation quality, reasoning ability, or safety.

A nonsignificant difference does not establish equivalence.

Results from different evaluation protocols should not be compared without controlling for protocol changes.

## Source artifact

- Report: `results/three-way/evaluation-46297666745-attempt-1/three_way_comparison.json`
- SHA-256: `8c12d88122176df9ca68ed2215908799ae9af24c06a74831ef07ed998c814f0a`
