# Evaluating Supervised Fine-Tuning and Direct Preference Optimization in Qwen3-1.7B

### A Controlled Study of Hyperparameter Sensitivity, Training Duration, and Reproducibility

**Author:** Hamed Hani, Ph.D.  
**Project:** AlignLab  
**Date:** December 2026  
**Repository:** https://github.com/hamedhoney/alignlab

---

## Abstract

Language model post-training commonly combines supervised fine-tuning
(SFT) with preference optimization to improve model behavior. However,
improvements in optimization objectives and validation metrics do not
necessarily translate into improved independent evaluation performance.

This study investigates supervised fine-tuning and Direct Preference
Optimization (DPO) using Qwen3-1.7B and parameter-efficient fine-tuning.

Nine DPO experiments were conducted to examine learning-rate
sensitivity, preference optimization strength, training duration,
and training-seed variability. Experimental controls included
immutable model revisions, frozen preference datasets, cryptographic
artifact verification, dataset contamination audits, and verified
parent-child model lineage.

The selected DPO configuration achieved 72.5% validation reward
accuracy. Increasing the optimization budget from 200 to 500 steps
reduced validation accuracy to 70.0%, despite increasing reward margins.
Three independent training seeds produced a mean validation reward
accuracy of 69.0%, with a sample standard deviation of 5.63 percentage
points.

Five model variants were subsequently evaluated on 500 held-out
preference pairs. Preference accuracy increased from 57.2% for the
base model to 60.0% following supervised fine-tuning. The three DPO
adapters achieved accuracies between 59.6% and 60.4%.

None of the ten pairwise model comparisons reached statistical
significance following Holm correction.

These findings highlight the importance of independent evaluation,
multiple training seeds, controlled experimental design, and
statistical uncertainty when assessing language model post-training.

**Keywords:** large language models, supervised fine-tuning,
direct preference optimization, QLoRA, reproducibility,
preference learning, statistical evaluation, model provenance.

---

## 1. Introduction

Supervised fine-tuning and preference optimization are widely used
to adapt pretrained language models to instruction-following and
human preference objectives.

Supervised fine-tuning optimizes the likelihood of desired responses,
whereas preference optimization attempts to increase the relative
probability of preferred responses over rejected alternatives.

Direct Preference Optimization provides an alternative to reinforcement
learning approaches that require a separately trained reward model.
Its objective directly optimizes preference relationships using a
reference policy.

Despite its computational advantages, DPO introduces several
experimental considerations:

- Sensitivity to learning rate.
- Sensitivity to the preference scaling parameter beta.
- Dependence on the quality of the reference policy.
- Dependence on training duration.
- Variability across training seeds.
- Potential disagreement between optimization metrics and independent
  model evaluation.

AlignLab was developed to investigate these considerations within
a reproducible, artifact-verified experimental framework.

### 1.1 Research Questions

This study addresses six research questions:

1. Does research-scale supervised fine-tuning improve held-out
   preference-ranking accuracy relative to the base model?

2. How sensitive is DPO validation performance to learning rate
   and beta?

3. Does increasing the optimization budget improve preference
   accuracy?

4. How reproducible is DPO performance across training seeds?

5. Does reference-relative validation reward accuracy correspond
   to absolute held-out preference accuracy?

6. Does DPO establish statistically significant improvement over
   the supervised fine-tuned model?

### 1.2 Contributions

The principal contributions are:

- A reproducible SFT and DPO experimental platform.
- A controlled six-trial DPO hyperparameter study.
- An investigation of extended optimization budgets.
- A three-seed DPO reproducibility study.
- Cryptographic verification of model and dataset artifacts.
- A contamination-audited five-model held-out evaluation.
- Paired statistical analysis with multiple-comparison correction.
- Transparent reporting of positive and negative findings.

---

## 2. Methods

### 2.1 Base Model

All research experiments use Qwen3-1.7B.

The base model is pinned to the following immutable revision:

    70d244cc86ccca08cf5af4e1e306ecf908b1ad5e

Parameter-efficient adaptation is performed using LoRA and
quantized model loading.

The experimental infrastructure uses PyTorch, Hugging Face
Transformers, PEFT, TRL, and bitsandbytes.

GPU execution is orchestrated through GitHub Actions and Kaggle.

### 2.2 Supervised Fine-Tuning

Supervised fine-tuning uses the `yahma/alpaca-cleaned` dataset,
pinned to revision:

    12567cabf869d7c92e573c7c783905fc160e9639

Three SFT profiles support incremental development and research-scale
training.

| Profile | Training Examples | Validation Examples |
|---|---:|---:|
| Smoke | 100 | 20 |
| Pilot | 2,000 | 200 |
| Research | 10,000 | 500 |

The research SFT adapter serves as the parent model for all nine
research DPO experiments.

Its verified experiment identity is:

    sft-74e954183e67

Its immutable Hugging Face revision is:

    7ab2a5223a6cb1c6a8d95a35be7d23c34d7904ac

### 2.3 Direct Preference Optimization

DPO optimizes the relative likelihood of preferred and rejected
responses with respect to a reference policy.

The objective can be expressed as:

$$
\mathcal{L}_{DPO} =
-\mathbb{E}_{(x,y_w,y_l)}
\left[
\log \sigma
\left(
\beta
\left[
\log \frac{\pi_\theta(y_w|x)}
{\pi_{\mathrm{ref}}(y_w|x)}
-
\log \frac{\pi_\theta(y_l|x)}
{\pi_{\mathrm{ref}}(y_l|x)}
\right]
\right)
\right]
$$

where:

- $x$ is the input prompt.
- $y_w$ is the preferred response.
- $y_l$ is the rejected response.
- $\pi_\theta$ is the trainable policy.
- $\pi_{\mathrm{ref}}$ is the frozen reference policy.
- $\beta$ controls preference optimization scaling.
- $\sigma$ is the logistic sigmoid function.

Both the trainable policy and reference policy are initialized
from the verified research SFT adapter.

Runtime audits verify that the trainable policy changes while
the reference adapter remains unchanged.

### 2.4 Preference Dataset

Preference optimization uses `trl-lib/ultrafeedback_binarized`,
pinned to revision:

    47124cb5778f5d50de1c7676a412828f3ea7c555

The research DPO dataset contains:

- 2,000 training preference pairs.
- 200 validation preference pairs.
- A fixed dataset selection seed of 42.

The frozen selection fingerprint is:

    929eae28d38cc070f9ce48e04377915624c6241e8e4bb75473ca303b957d69e6

Dataset integrity is maintained through ordered prompt, response,
and record hashes.

### 2.5 Hyperparameter Study

Six configurations investigate learning-rate and beta sensitivity.

| Trial | Learning Rate | Beta | Steps |
|---|---:|---:|---:|
| baseline | 5e-6 | 0.10 | 200 |
| lr-medium | 1e-5 | 0.10 | 200 |
| lr-high | 2e-5 | 0.10 | 200 |
| beta-low | 1e-5 | 0.05 | 200 |
| beta-medium | 1e-5 | 0.20 | 200 |
| beta-high | 1e-5 | 0.50 | 200 |

All six experiments use training seed 42 and the same frozen
training and validation dataset.

The selected configuration is determined using validation reward
accuracy before examining the held-out benchmark.

This study is a targeted hyperparameter sweep rather than a full
factorial experimental design.

### 2.6 Training Configuration

| Parameter | Value |
|---|---:|
| Training examples | 2,000 |
| Validation examples | 200 |
| Maximum sequence length | 1,024 |
| Maximum prompt length | 512 |
| Training batch size | 1 |
| Evaluation batch size | 1 |
| Gradient accumulation steps | 4 |
| Maximum gradient norm | 1.0 |
| Initial FP16 loss scale | 128 |
| Warmup ratio | 0.05 |
| Logging interval | 5 steps |
| Evaluation interval | 25 steps |
| Checkpoint interval | 50 steps |

### 2.7 Training Budget Study

The selected baseline configuration is repeated using a
500-step optimization budget.

The learning rate, beta, parent model, dataset, and training
seed remain unchanged.

Changing the maximum optimizer steps also changes the learning-rate
schedule and warmup duration. Therefore, the experiment measures
the effect of the complete optimization-budget configuration,
rather than isolating optimizer-step count alone.

### 2.8 Multi-Seed Reproducibility

The selected 200-step baseline configuration is replicated using
training seeds 123 and 456.

The dataset selection seed remains fixed at 42.

All three published adapters are independently verified, and their
ordered dataset content is compared.

The audit evaluates prompt, record, and response hashes for both
training and validation datasets.

All 18 reported content checks pass.

### 2.9 Held-Out Evaluation

The final evaluation uses the frozen benchmark:

    ultrafeedback-clean-v1

The benchmark contains 500 preference pairs selected from the
test split of UltraFeedback.

Its selection fingerprint is:

    2a97df3bf9565a3c8f73ca0e20f6492c863496fcdd17f6f03783615d8d79638c

The following five models are evaluated:

1. Qwen3-1.7B base.
2. Research SFT.
3. DPO seed 42.
4. DPO seed 123.
5. DPO seed 456.

All models use identical benchmark examples and scoring protocols.

The primary evaluation metric is mean-token conditional
log-probability preference accuracy.

For each response, the mean-token score is:

$$
s_\theta(x,y)=
\frac{1}{T_y}
\sum_{t=1}^{T_y}
\log \pi_\theta(y_t|x,y_{<t})
$$

Preference accuracy is:

$$
A_\theta=
\frac{1}{N}
\sum_{i=1}^{N}
\mathbf{1}
\left[
s_\theta(x_i,y_{w,i}) >
s_\theta(x_i,y_{l,i})
\right]
$$

Tied scores count as incorrect.

This metric differs from DPO validation reward accuracy, which
measures preference ordering relative to the reference policy.

| Evaluation Parameter | Value |
|---|---|
| Benchmark pairs | 500 |
| Maximum context length | 2,048 |
| Quantization | 4-bit NF4 |
| Compute precision | FP16 |
| Accelerator | Tesla T4 |
| Model-pair evaluations | 2,500 |
| Completion scoring passes | 5,000 |

No preference pairs were truncated during the final evaluation.

### 2.10 Statistical Analysis

Per-model preference accuracy is accompanied by 95% bootstrap
confidence intervals.

Paired bootstrap resampling uses identical sampled benchmark
indices across compared models.

The analysis uses 10,000 bootstrap iterations with a fixed
random seed of 42.

Exact McNemar tests evaluate paired differences in correctness
between model variants.

Holm correction is applied across all ten pairwise model
comparisons.

The significance threshold is 0.05.

Training-seed variability is summarized using the arithmetic
mean, sample standard deviation, and observed range.

Bootstrap intervals quantify benchmark sampling uncertainty
conditional on the trained adapters. They do not quantify
training-seed uncertainty.

---

## 3. Results

### 3.1 Hyperparameter Sensitivity

| Trial | Learning Rate | Beta | Reward Accuracy | Normalized Margin | Runtime |
|---|---:|---:|---:|---:|---:|
| baseline | 5e-6 | 0.10 | 72.50% | 1.5708 | 44.85 min |
| lr-high | 2e-5 | 0.10 | 71.50% | 4.4257 | 46.04 min |
| beta-low | 1e-5 | 0.05 | 71.00% | 3.0428 | 47.13 min |
| lr-medium | 1e-5 | 0.10 | 70.50% | 2.7485 | 46.69 min |
| beta-medium | 1e-5 | 0.20 | 70.50% | 2.2868 | 41.11 min |
| beta-high | 1e-5 | 0.50 | 70.50% | 1.5604 | 47.66 min |

Validation reward accuracy ranged from 70.5% to 72.5%.

The baseline configuration achieved the highest observed
validation accuracy and was selected for subsequent experiments.

Higher learning rates and alternative beta values did not
improve the primary validation metric in this sweep.

However, the observed differences were small, and the
single-seed design does not establish statistical superiority
of the selected configuration.

### 3.2 Training Budget

| Metric | Baseline | Extended |
|---|---:|---:|
| Optimizer steps | 200 | 500 |
| Peak validation accuracy | 73.00% | 72.00% |
| Peak evaluation steps | 175 | 150, 175 |
| Final validation accuracy | 72.50% | 70.00% |
| Peak-to-final decline | 0.50 pp | 2.00 pp |
| Final reward margin | 0.1571 | 0.2982 |
| Runtime | 44.85 min | 114.39 min |

Increasing the optimization budget reduced final validation
reward accuracy by 2.5 percentage points.

The final reward margin increased by approximately 89.8%,
while runtime increased by a factor of approximately 2.55.

The extended experiment achieved its peak validation accuracy
at steps 150 and 175.

Subsequent optimization did not improve the primary validation
metric.

### 3.3 Multi-Seed Reproducibility

| Seed | Validation Reward Accuracy | Reward Margin | Runtime |
|---:|---:|---:|---:|
| 42 | 72.50% | 0.1571 | 44.85 min |
| 123 | 72.00% | 0.1606 | 47.89 min |
| 456 | 62.50% | 0.1281 | 43.71 min |

The mean validation reward accuracy was 69.00%.

The sample standard deviation was 5.63 percentage points,
and the observed range was 10.00 percentage points.

The seed-dependent accuracy range exceeded the observed
two-percentage-point range across the original hyperparameter
sweep.

All three adapters passed model lineage verification and
ordered dataset-content equivalence checks.

These findings indicate sensitivity to training randomness
under the investigated configuration, although the small
number of seeds limits generalization.

### 3.4 Held-Out Preference Accuracy

| Model | Accuracy | Correct Pairs | 95% CI |
|---|---:|---:|---:|
| Qwen3-1.7B base | 57.20% | 286 | 52.8-61.8% |
| Research SFT | 60.00% | 300 | 55.6-64.2% |
| DPO seed 42 | 59.60% | 298 | 55.2-64.0% |
| DPO seed 123 | 59.60% | 298 | 55.2-64.0% |
| DPO seed 456 | 60.40% | 302 | 56.2-64.6% |

Research SFT improved the observed preference accuracy by
2.8 percentage points relative to the base model.

The three DPO adapters achieved a mean held-out accuracy
of 59.87%.

Relative to research SFT, the individual DPO accuracy
differences ranged from -0.4 to +0.4 percentage points.

The mean DPO accuracy was approximately 0.13 percentage
points lower than the research SFT accuracy.

### 3.5 Pairwise Statistical Comparisons

| Model A | Model B | B Minus A | Holm-adjusted p |
|---|---|---:|---:|
| Base | SFT | +2.80 pp | 1.0000 |
| Base | DPO 42 | +2.40 pp | 1.0000 |
| Base | DPO 123 | +2.40 pp | 1.0000 |
| Base | DPO 456 | +3.20 pp | 0.9703 |
| SFT | DPO 42 | -0.40 pp | 1.0000 |
| SFT | DPO 123 | -0.40 pp | 1.0000 |
| SFT | DPO 456 | +0.40 pp | 1.0000 |
| DPO 42 | DPO 123 | 0.00 pp | 1.0000 |
| DPO 42 | DPO 456 | +0.80 pp | 1.0000 |
| DPO 123 | DPO 456 | +0.80 pp | 1.0000 |

None of the ten comparisons reached statistical significance
after Holm correction.

The results therefore do not establish statistically significant
improvement from either SFT or DPO on the investigated benchmark.

They also do not establish equivalence between model variants.

### 3.6 Validation Versus Held-Out Performance

| Seed | Validation Reward Accuracy | Held-Out Accuracy |
|---:|---:|---:|
| 42 | 72.50% | 59.60% |
| 123 | 72.00% | 59.60% |
| 456 | 62.50% | 60.40% |
| Mean | 69.00% | 59.87% |
| Sample SD | 5.63 pp | 0.46 pp |
| Range | 10.00 pp | 0.80 pp |

The seed with the lowest validation reward accuracy achieved
the highest observed held-out absolute preference accuracy.

This result demonstrates disagreement between model rankings
under the two evaluation protocols.

Because the metrics and datasets differ, the result should
not be interpreted as a direct measurement of generalization
or as evidence that lower validation accuracy causes better
held-out performance.

### 3.7 Computational Cost

| Experiment Group | Reported Runtime |
|---|---:|
| Six-trial DPO sweep | 273.48 min |
| Extended DPO experiment | 114.39 min |
| Additional seed replications | 91.60 min |
| Total research DPO training | 479.47 min |
| Five-model evaluation | 17.93 min |

The nine research DPO experiments required approximately
7.99 hours of reported training runtime.

The final evaluation required approximately 18 minutes.

These totals exclude SFT training, smoke experiments, CPU
verification, artifact transfer, and failed or incomplete runs.

---

## 4. Discussion

### 4.1 Hyperparameter Selection

The selected baseline achieved the highest observed validation
reward accuracy among six configurations.

Nevertheless, the differences across configurations were
relatively small compared with the variability observed across
training seeds.

This suggests that single-seed hyperparameter rankings should
be interpreted cautiously.

A stronger experimental design would repeat each hyperparameter
configuration across multiple seeds and evaluate both mean
performance and training variability.

### 4.2 Optimization Objective Versus Preference Accuracy

The extended training experiment produced larger reward margins
but lower final validation accuracy.

This illustrates that increasing the separation between preferred
and rejected response rewards does not necessarily improve the
fraction of correctly ranked preference pairs.

Potential explanations include diminishing optimization returns,
changes in the distribution of preference margins, and the
different learning-rate schedules associated with the two
training budgets.

The experiment does not establish which mechanism caused the
observed decline.

### 4.3 Training Randomness

The three-seed study identified substantial variability in
reference-relative validation reward accuracy.

Because the ordered training and validation dataset content
was verified to be identical, differences in the recorded
dataset selection cannot explain the observed variability.

Training randomness and potentially nondeterministic runtime
operations remain plausible contributing factors.

Additional replications would be necessary to characterize
the distribution of training outcomes reliably.

### 4.4 Independent Evaluation

The final held-out evaluation did not establish consistent
improvement from DPO over research SFT.

This is an important negative result.

The investigated DPO configuration may improve its reference-relative
training objective without improving absolute preference ranking
under the selected held-out scoring protocol.

Alternative explanations include:

- Limited preference dataset size.
- Insufficient statistical power.
- Metric mismatch.
- Reference policy characteristics.
- Model capacity limitations.
- Hyperparameter sensitivity.
- Differences between likelihood ranking and generation quality.

The current experiments do not isolate these explanations.

### 4.5 Statistical Interpretation

None of the paired comparisons reached statistical significance
after multiple-comparison correction.

Consequently, the observed accuracy differences should be
reported as descriptive point estimates.

The results do not justify claims that one model is definitively
superior or that all models are equivalent.

Future studies should define a practically meaningful effect size
and use paired disagreement rates to determine an appropriate
benchmark sample size.

### 4.6 Engineering Implications

The AlignLab infrastructure demonstrates several practices
relevant to production-oriented machine learning research:

- Immutable model and dataset identities.
- Explicit GPU execution authorization.
- Separation of staging, training, collection, and publication.
- Automated runtime integrity verification.
- Parent-child model lineage validation.
- Reproducible statistical analysis.
- Artifact-driven visualization.
- Preservation of negative experimental findings.

These practices reduce the risk of silently mixing incompatible
experiments or drawing conclusions from unverified artifacts.

---

## 5. Limitations

1. All research experiments use one 1.7B-parameter model family.

2. The DPO training dataset contains only 2,000 preference pairs.

3. The hyperparameter sweep is not a full factorial design.

4. Only three training seeds were investigated.

5. The training-budget comparison changes both optimization
   duration and the learning-rate schedule.

6. The held-out benchmark contains 500 preference pairs,
   limiting statistical power for small model differences.

7. Reference-relative validation reward accuracy and absolute
   held-out preference accuracy are different metrics.

8. Conditional likelihood ranking does not directly measure
   human-assessed generation quality.

9. Exact-match contamination checks cannot exclude semantic
   duplication or base-model pretraining contamination.

10. Bootstrap confidence intervals assume independent benchmark
    pairs and condition on the trained models.

11. Quantized inference may differ from full-precision inference.

12. Hardware and numerical nondeterminism cannot be fully excluded.

13. Scheduled checkpoints do not establish that intermediate
    adapter weights remain available.

14. The experiments do not establish model equivalence.

---

## 6. Future Work

### 6.1 Group Relative Policy Optimization

Future research will investigate Group Relative Policy
Optimization (GRPO) using verifiable reward functions.

The proposed research will examine:

- Mathematical reasoning tasks.
- Answer correctness rewards.
- Structured output validation.
- Reward variance within generated groups.
- Policy stability and KL divergence.
- Response length and reward exploitation.
- Multi-seed reproducibility.
- Independent reasoning evaluation.

### 6.2 Expanded Preference Optimization

Future DPO experiments may investigate:

- Larger preference datasets.
- Multi-seed hyperparameter selection.
- Alternative reference policies.
- Checkpoint selection strategies.
- Additional model families.
- Full-precision evaluation sensitivity.

### 6.3 Generation-Based Evaluation

Future evaluation should supplement conditional likelihood
ranking with actual response generation.

Potential evaluation dimensions include instruction following,
reasoning correctness, response relevance, factual accuracy,
and independently assessed preference quality.

Any additional model selection should use a separate validation
benchmark rather than reusing the completed held-out test set.

---

## 7. Reproducibility and Artifact Availability

### 7.1 Verified Model Identities

| Model | Experiment ID | Immutable Revision |
|---|---|---|
| Research SFT | sft-74e954183e67 | 7ab2a5223a6cb1c6a8d95a35be7d23c34d7904ac |
| DPO seed 42 | dpo-31621bbe138c | c8fa2fd1fb7b02e4eda8762c23972663991daab0 |
| DPO seed 123 | dpo-dac7504cd5ac | fd0442cc4dc49cc7b38d9520d590fc83c383b6fe |
| DPO seed 456 | dpo-a6dc6a21751f | 1094f330eaeedf7858f947456441c92041549f14 |

All four research adapters have verified model identities and
verified Kaggle distributions.

Some model repositories and datasets require authorized access.

### 7.2 Research Artifacts

| Artifact | Repository Location |
|---|---|
| SFT training diagnostics | ../results/sft-training/ |
| DPO experiment results | ../results/dpo-experiments/ |
| Hyperparameter comparison | ../results/dpo-comparison/ |
| Training budget analysis | ../results/dpo-profiles/ |
| Training dynamics | ../results/dpo-dynamics/ |
| Seed reproducibility | ../results/dpo-replications/ |
| Dataset provenance audit | ../results/dpo-seed-provenance/ |
| Model distributions | ../results/registered-distributions/ |
| Final evaluation | ../results/five-model/47616685391-1/ |

### 7.3 Software Availability

The AlignLab source code, experiment orchestration workflows,
model registry, diagnostic modules, and statistical reports
are maintained at:

https://github.com/hamedhoney/alignlab

The interactive research dashboard is available at:

https://alignlab.streamlit.app

---

## 8. Conclusion

This study investigated supervised fine-tuning and Direct
Preference Optimization in Qwen3-1.7B through nine controlled
DPO experiments and an independent five-model evaluation.

The selected DPO configuration achieved 72.5% validation
reward accuracy, but increasing the training budget reduced
accuracy despite increasing reward margins.

Independent training seeds produced substantial variability
in reference-relative validation performance.

On the 500-pair held-out benchmark, supervised fine-tuning
and DPO produced modest positive point estimates relative to
the base model. However, no pairwise model comparison reached
statistical significance after multiple-comparison correction.

DPO did not demonstrate consistent improvement over the
research SFT parent under the investigated evaluation protocol.

The results emphasize the importance of independent evaluation,
multiple training seeds, statistical uncertainty, and transparent
reporting of negative findings.

AlignLab provides a reproducible foundation for extending this
research to additional post-training methods, including
verifiable-reward reinforcement learning.

---

## References

1. Rafailov R, Sharma A, Mitchell E, Ermon S, Manning CD,
   Finn C. Direct Preference Optimization: Your Language
   Model Is Secretly a Reward Model. Advances in Neural
   Information Processing Systems. 2023.
   https://arxiv.org/abs/2305.18290

2. Hu EJ, Shen Y, Wallis P, et al. LoRA: Low-Rank Adaptation
   of Large Language Models. International Conference on
   Learning Representations. 2022.
   https://arxiv.org/abs/2106.09685

3. Dettmers T, Pagnoni A, Holtzman A, Zettlemoyer L.
   QLoRA: Efficient Finetuning of Quantized LLMs.
   Advances in Neural Information Processing Systems. 2023.
   https://arxiv.org/abs/2305.14314

4. Yang A, et al. Qwen3 Technical Report. 2025.
   https://arxiv.org/abs/2505.09388

5. Cui G, Yuan L, Ding N, et al. UltraFeedback:
   Boosting Language Models with Scaled AI Feedback.
   2023.
   https://arxiv.org/abs/2310.01377

6. Holm S. A simple sequentially rejective multiple
   test procedure. Scandinavian Journal of Statistics.
   1979;6(2):65-70.

7. McNemar Q. Note on the sampling error of the difference
   between correlated proportions or percentages.
   Psychometrika. 1947;12:153-157.

8. Efron B, Tibshirani RJ. An Introduction to the Bootstrap.
   Chapman & Hall/CRC; 1993.

9. Shao Z, Wang P, Zhu Q, et al. DeepSeekMath: Pushing
   the Limits of Mathematical Reasoning in Open Language
   Models. 2024.
   https://arxiv.org/abs/2402.03300
