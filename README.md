
# AlignLab

**A reproducible research and engineering platform for large language model alignment, preference optimization, and statistical evaluation.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E)
![Kaggle](https://img.shields.io/badge/Kaggle-GPU-20BEFF?logo=kaggle&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Ruff](https://img.shields.io/badge/Linting-Ruff-D7FF64)
![uv](https://img.shields.io/badge/Package%20Manager-uv-261230)
![GitHub Actions](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)

[Interactive Dashboard](https://alignlab.streamlit.app) |
[GitHub Actions](https://github.com/hamedhoney/alignlab/actions) |
[Hugging Face](https://huggingface.co/hamedready) |
[Kaggle](https://www.kaggle.com/hamedhani)

---

## Overview

AlignLab is an end-to-end LLM post-training platform for
investigating how supervised fine-tuning (SFT), Direct Preference
Optimization (DPO), and evaluation methodology influence language
model behavior.

Built around Qwen3-1.7B, the platform combines parameter-efficient
fine-tuning, controlled preference optimization experiments,
contamination-aware dataset selection, statistical analysis,
artifact verification, and automated experiment tracking.

Rather than focusing exclusively on benchmark improvements,
AlignLab emphasizes experimental validity, reproducibility,
numerical stability, and transparent reporting of both positive
and negative results.

The project is designed to support the complete alignment lifecycle,
from dataset preparation and GPU training to model publication,
evaluation, and interactive research visualization.

## Key Features

| Component | Capabilities |
|---|---|
| Supervised fine-tuning | QLoRA, configurable training profiles, mixed-precision training |
| Preference optimization | DPO with separate policy and frozen reference adapters |
| Experiment orchestration | GitHub Actions and Kaggle GPU execution |
| Hyperparameter optimization | Controlled learning-rate and beta sweeps |
| Dataset integrity | Frozen selections, deterministic sampling, contamination audits |
| Model registry | Versioned model identities, lineage, and publication status |
| Artifact verification | SHA-256 fingerprints and immutable model revisions |
| Model evaluation | Paired preference scoring and three-way comparisons |
| Statistical analysis | Wilson intervals, paired bootstrap, exact McNemar tests |
| Multiple comparisons | Holm–Bonferroni correction |
| Error analysis | Response-length associations, truncation, model regressions |
| Training diagnostics | Loss curves, gradient statistics, FP16 stability |
| Experiment tracking | Searchable artifact history and experiment comparison |
| Interactive dashboard | Streamlit and Plotly research visualization |
| Software quality | Python 3.12, uv, Ruff, pytest, GitHub Actions |

## System Architecture

```mermaid
flowchart TD
    A["Pinned Qwen3-1.7B Base Model"]
    B["Dataset Preparation"]
    C["QLoRA Supervised Fine-Tuning"]
    D["Training Diagnostics"]
    E["Adapter Verification"]
    F["Hugging Face Model Registry"]
    G["Kaggle Adapter Distribution"]
    H["Frozen DPO Dataset Selection"]
    I["Contamination Audit"]
    J["DPO Experiment Staging"]
    K["GPU Submission Validation"]
    L["DPO Training"]
    M["Runtime Integrity Audit"]
    N["Hyperparameter Comparison"]
    O["Held-Out Model Evaluation"]
    P["Statistical Analysis"]
    Q["Error and Bias Analysis"]
    R["Experiment Artifact Repository"]
    S["Streamlit Dashboard"]

    A --> C
    B --> C
    C --> D
    C --> E
    E --> F
    F --> G
    B --> H
    H --> I
    G --> J
    I --> J
    J --> K
    K --> L
    L --> M
    M --> N
    N --> O
    A --> O
    F --> O
    O --> P
    O --> Q
    D --> R
    M --> R
    N --> R
    P --> R
    Q --> R
    R --> S
```

## Experimental Results

### Supervised Fine-Tuning

Three SFT training profiles support incremental development,
runtime verification, and research-scale experimentation.

| Profile | Training Examples | Validation Examples | Status |
|---|---:|---:|---|
| Smoke | 100 | 20 | Verified |
| Pilot | 2,000 | 200 | Verified |
| Research | 10,000 | 500 | Verified |

The research-scale adapter has completed training, publication
to Hugging Face, model registry registration, and verified
distribution to Kaggle.

### SFT Training Performance

| Metric | Pilot | Research |
|---|---:|---:|
| Training examples | 2,000 | 10,000 |
| Optimizer steps | 250 | 1,250 |
| Training loss | 1.3231 | 1.2268 |
| Final validation loss | 1.2312 | 1.1716 |
| Validation token accuracy | 68.29% | 69.38% |
| Validation perplexity | 3.425 | 3.227 |
| Training runtime | 24.46 min | 117.50 min |
| Training samples/sec | 1.363 | 1.418 |

The research experiment processed five times as many training
examples as the pilot experiment and achieved lower recorded
validation loss.

These metrics are descriptive. The validation datasets differ
between profiles, so the results do not independently establish
that the research adapter is superior on a common benchmark.

### Historical Three-Way Preference Evaluation

A contamination-controlled evaluation benchmark containing
500 preference pairs was used to compare the base model,
an earlier SFT adapter, and an earlier DPO adapter.

The evaluation scores preferred and rejected completions using
conditional log probabilities under a shared prompt context.

The following results are from the historical context-length
sensitivity experiment.

| Context Length | Base | SFT | DPO | Truncation Rate |
|---:|---:|---:|---:|---:|
| 512 | 58.4% | 59.0% | 59.0% | 40.2% |
| 1,024 | 57.2% | 58.8% | 58.8% | 6.4% |
| 2,048 | 57.2% | 58.8% | 58.6% | 0.0% |

At a context length of 2,048 tokens, all 500 preference pairs
were evaluated without recorded truncation.

The historical SFT and DPO adapters achieved modest numerical
improvements over the base model. DPO did not consistently
outperform SFT.

These results motivate stronger training experiments and
paired statistical analysis rather than unsupported claims
of alignment improvement.

> These are historical adapter results, not results from the
> newly trained research-scale SFT adapter or the current
> research-parent DPO experiment.

### Scoring Method Sensitivity

The evaluation also compares mean-token log probability
against total completion log probability.

Results at a context length of 512 tokens:

| Model | Mean-Token Accuracy | Total Logprob Accuracy | Difference |
|---|---:|---:|---:|
| Base | 58.4% | 45.4% | +13.0 pp |
| SFT | 59.0% | 45.8% | +13.2 pp |
| DPO | 59.0% | 46.0% | +13.0 pp |

The observed scoring-method differences are substantially
larger than the differences between model variants.

This highlights the importance of controlling evaluation
methodology, response length, and truncation when interpreting
preference optimization experiments.

### Context-Length Tradeoffs

Increasing the evaluation context from 512 to 2,048 tokens:

- Reduced the recorded truncation rate from 40.2% to 0%.
- Increased evaluation runtime by approximately 35–37%.
- Produced relatively small changes in preference accuracy.
- Preserved the same benchmark selection and model identities.

These findings demonstrate the importance of reporting both
evaluation quality and computational efficiency.

## Research-Scale DPO

The current DPO experiment uses the verified research SFT
adapter as its initialization and reference parent.

### Baseline Configuration

| Parameter | Value |
|---|---|
| Base model | Qwen/Qwen3-1.7B |
| SFT parent | sft-research |
| SFT training examples | 10,000 |
| Preference dataset | UltraFeedback Binarized |
| DPO training pairs | 2,000 |
| DPO validation pairs | 200 |
| Learning rate | 5e-6 |
| DPO beta | 0.10 |
| Optimizer steps | 200 |
| Maximum sequence length | 1,024 |
| Maximum prompt length | 512 |
| Per-device batch size | 1 |
| Gradient accumulation | 4 |
| Initial FP16 loss scale | 128 |
| Maximum gradient norm | 1.0 |
| Warmup ratio | 0.05 |
| Evaluation interval | 25 steps |
| Random seed | 42 |
| GPU accelerator | NVIDIA Tesla T4 |

**Current status:** baseline experiment in progress;
final training metrics and runtime verification pending.

### Hyperparameter Sweep

The experiment infrastructure supports six controlled
hyperparameter configurations.

| Trial | Learning Rate | Beta | Optimizer Steps |
|---|---:|---:|---:|
| baseline | 5e-6 | 0.10 | 200 |
| lr-medium | 1e-5 | 0.10 | 200 |
| lr-high | 2e-5 | 0.10 | 200 |
| beta-low | 1e-5 | 0.05 | 200 |
| beta-medium | 1e-5 | 0.20 | 200 |
| beta-high | 1e-5 | 0.50 | 200 |

All trials are designed to share the same:

- Verified parent adapter.
- Base model revision.
- Frozen training and validation selections.
- Training budget.
- Random seed.
- Context-length configuration.
- Runtime verification requirements.

Hyperparameter selection uses validation preference metrics.
Raw DPO loss is not used to rank experiments across different
beta values.

The comparison infrastructure also supports beta-normalized
reward margins, runtime comparisons, and Pareto-frontier
analysis.

The held-out evaluation benchmark is reserved for final
model assessment rather than hyperparameter selection.

## Training Methodology

### QLoRA Supervised Fine-Tuning

AlignLab uses quantized low-rank adaptation to reduce the
memory requirements of language model fine-tuning.

The SFT implementation includes:

- 4-bit NF4 model quantization.
- Low-rank adapter training.
- Configurable LoRA rank and scaling.
- Gradient accumulation.
- Mixed-precision training.
- Gradient clipping.
- Configurable FP16 loss scaling.
- Training and validation loss monitoring.
- Adapter and tokenizer export.
- Dataset and experiment manifest generation.

The research SFT configuration uses LoRA rank 16 and alpha 32.

### Direct Preference Optimization

DPO optimizes the policy model using preferred and rejected
response pairs relative to a reference policy.

AlignLab implements separate policy and reference adapters
initialized from the verified SFT parent.

Runtime audits are designed to verify:

- Correct policy adapter initialization.
- Correct reference adapter initialization.
- Trainable parameter selection.
- Optimizer parameter membership.
- Gradient propagation.
- Policy parameter updates.
- Reference parameter preservation.
- Adapter switching behavior.
- Finite recorded training metrics.
- Completion of the configured optimizer-step budget.

For standard sigmoid DPO, identical initial policy and
reference distributions should produce an initial objective
near ln(2), approximately 0.693.

This provides a useful initialization sanity check, but does
not independently establish correct training behavior.

## Model Registry and Lineage

AlignLab maintains a versioned model registry that records
model identities, ancestry, training profiles, publication
metadata, and verification status.

```mermaid
flowchart TD
    A["Qwen3-1.7B Base"]
    B["SFT Smoke — 100 examples"]
    C["SFT Pilot — 2,000 examples"]
    D["SFT Research — 10,000 examples"]
    E["DPO Smoke"]
    F["Research DPO Baseline"]
    G["Research DPO Sweep"]
    H["Selected DPO Adapter"]

    A --> B
    A --> C
    A --> D
    B --> E
    D --> F
    F -. "Runtime validation" .-> G
    G -. "Validation-based selection" .-> H

    classDef verified fill:#166534,color:#ffffff,stroke:#22c55e
    classDef active fill:#854d0e,color:#ffffff,stroke:#eab308
    classDef planned fill:#334155,color:#ffffff,stroke:#64748b

    class A,B,C,D,E verified
    class F active
    class G,H planned
```

| Model | Method | Status |
|---|---|---|
| qwen3-base | Base | Pinned |
| sft-smoke | SFT | Verified |
| sft-pilot | SFT | Verified |
| sft-research | SFT | Verified and distributed |
| dpo-smoke | DPO | Runtime validated |
| Research DPO baseline | DPO | Experiment in progress |

The research DPO baseline is an experiment in progress,
not yet a verified published model.

### Published SFT Adapters

| Adapter | Hugging Face Repository |
|---|---|
| Smoke | [Qwen3 SFT Smoke](https://huggingface.co/hamedready/alignlab-qwen3-1.7b-sft-verified) |
| Pilot | [Qwen3 SFT Pilot](https://huggingface.co/hamedready/alignlab-qwen3-1.7b-sft-pilot) |
| Research | [Qwen3 SFT Research](https://huggingface.co/hamedready/alignlab-qwen3-1.7b-sft-research) |

### Kaggle Adapter Distribution

| Adapter | Kaggle Dataset |
|---|---|
| Smoke | [QLoRA Adapter](https://www.kaggle.com/datasets/hamedhani/alignlab-qlora-adapter) |
| Pilot | [SFT Pilot Adapter](https://www.kaggle.com/datasets/hamedhani/alignlab-sft-pilot-adapter) |
| Research | [SFT Research Adapter](https://www.kaggle.com/datasets/hamedhani/alignlab-sft-research-adapter) |

Some model repositories and datasets are private and require
authorized access.

### Immutable Research Model Identity

```text
Base model:
Qwen/Qwen3-1.7B

Base revision:
70d244cc86ccca08cf5af4e1e306ecf908b1ad5e

Research SFT experiment:
sft-74e954183e67

Research SFT revision:
7ab2a5223a6cb1c6a8d95a35be7d23c34d7904ac

Research SFT adapter fingerprint:
74e954183e67adbab8afde92bb3629c7b4435d497e4df1e99e38ec21c6cec484

Research SFT manifest fingerprint:
b48715d8465b1303449d864ba0736ff9cc8bc77aabe4fd7d7501ed4180d058a2
```

The model registry prevents replacement of verified model
identities with incompatible publication metadata.

## Dataset Engineering

### Datasets

| Dataset | Purpose |
|---|---|
| [Alpaca Cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned) | Supervised instruction fine-tuning |
| [UltraFeedback Binarized](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized) | Preference optimization and evaluation |

### Dataset Integrity

Dataset selection is treated as a reproducible experiment
artifact rather than an implicit preprocessing operation.

The dataset infrastructure supports:

- Pinned dataset revisions.
- Deterministic sampling.
- Ordered prompt fingerprints.
- Ordered record fingerprints.
- Training and validation manifests.
- Exact-match overlap detection.
- Parent-specific contamination checks.
- Frozen preference dataset selections.
- Benchmark identity verification.
- Runtime dataset reconstruction and verification.

The research-parent DPO dataset contains 2,000 training pairs
and 200 validation pairs. Its staging report records ten
successful contamination comparisons.

### Frozen Dataset Identity

```text
Dataset:
trl-lib/ultrafeedback_binarized

Dataset revision:
47124cb5778f5d50de1c7676a412828f3ea7c555

Benchmark:
ultrafeedback-clean-v1

Benchmark selection fingerprint:
2a97df3bf9565a3c8f73ca0e20f6492c863496fcdd17f6f03783615d8d79638c

Research DPO selection fingerprint:
886f1ce80752001c0a45a1e220c32d8137728c586bdf940c0badb30c3e0303d1
```

Exact-match contamination checks do not establish the absence
of semantic duplication or base-model pretraining contamination.

## Evaluation Framework

### Preference Scoring

The primary evaluation metric is preference accuracy based on
mean conditional completion log probability.

The secondary metric uses total completion log probability.

The evaluation framework supports:

- Shared prompt context for preferred and rejected completions.
- Mean-token log-probability scoring.
- Total completion log-probability scoring.
- Explicit tie handling.
- Completion-length tracking.
- Prompt and completion truncation tracking.
- Per-example correctness flags.
- Per-example scoring margins.
- Evaluation throughput measurements.
- Context-length sensitivity analysis.

### Statistical Evaluation

The statistical evaluation infrastructure includes:

| Method | Purpose |
|---|---|
| Wilson confidence intervals | Uncertainty in individual model accuracy |
| Paired bootstrap | Confidence intervals for model accuracy differences |
| Exact McNemar test | Paired hypothesis testing |
| Holm correction | Family-wise multiple-comparison control |
| Discordant-pair analysis | Model improvements and regressions |
| Deterministic resampling | Reproducible statistical estimates |

Paired comparisons preserve the correspondence between
predictions on the same evaluation examples.

Statistical nonsignificance is not interpreted as evidence
of model equivalence.

### Error Analysis

The error-analysis framework investigates:

- Preference accuracy by response length.
- Mean-token versus total-log-probability scoring.
- Shorter-response selection rates.
- Length-margin correlations.
- Truncated versus untruncated examples.
- Base-to-SFT improvements and regressions.
- SFT-to-DPO improvements and regressions.
- Shared model failures.
- Example-level correctness patterns.
- Difficult examples ranked by scoring margins.

These analyses are descriptive and do not independently
establish causal response-length bias.

## Artifact Provenance and Verification

Reproducibility is a core design requirement of AlignLab.

Each supported experiment can record:

- Base model identifier and immutable revision.
- Parent adapter identity.
- Adapter fingerprint.
- Experiment manifest fingerprint.
- Dataset revision and selection fingerprint.
- Training configuration.
- Git commit identifier.
- Source notebook SHA-256.
- Staged notebook SHA-256.
- Artifact file inventory.
- Runtime verification results.

The research SFT distribution includes a verified inventory
of 15 files, including model weights, tokenizer artifacts,
experiment metadata, and dataset manifests.

### Verification Lifecycle

```mermaid
flowchart LR
    A["Train"] --> B["Export"]
    B --> C["Verify Locally"]
    C --> D["Publish"]
    D --> E["Verify Remotely"]
    E --> F["Register"]
    F --> G["Distribute"]
    G --> H["Verify Destination"]
    H --> I["Stage Experiment"]
    I --> J["Verify at Runtime"]
```

Artifact fingerprints establish consistency with recorded
identities. They are not a substitute for independently
authenticated signatures or trusted execution environments.

## Interactive Research Dashboard

The Streamlit application provides a read-only interface
for exploring AlignLab experiments and artifacts.

**Live dashboard:** [alignlab.streamlit.app](https://alignlab.streamlit.app)

### Dashboard Features

| Page | Functionality |
|---|---|
| Overview | Model performance and research pipeline |
| Model Registry | Model identities and publication status |
| Statistical Evaluation | Confidence intervals and paired comparisons |
| Error Analysis | Scoring associations and example-level exploration |
| Training Diagnostics | Training curves and numerical stability |
| Dataset Integrity | Frozen selections and contamination audits |
| DPO Sweep | Hyperparameter configurations and comparison reports |
| Context Sensitivity | Accuracy, truncation, and computational efficiency |
| Model Lineage | Interactive model ancestry and provenance |
| Experiment Tracker | Searchable experiment history and artifact comparison |

The dashboard loads committed research artifacts rather
than performing live model inference.

Missing experiment results are reported as unavailable
instead of being replaced with simulated performance data.

## Repository Structure

```text
alignlab/
├── .github/
│   └── workflows/           # CI and experiment orchestration
├── .streamlit/
│   └── config.toml          # Dashboard configuration
├── configs/
│   ├── model-registry.json  # Registered model identities
│   └── dpo-sweep.json       # DPO experiment configurations
├── kaggle/                  # Kaggle staging and execution
├── notebooks/
│   ├── 01_qlora_finetuning.ipynb
│   ├── 03_dpo_training.ipynb
│   └── 04_three_way_evaluation.ipynb
├── pages/
│   ├── 01_Model_Lineage.py
│   └── 02_Experiment_Tracker.py
├── results/                 # Recorded experiment artifacts
│   ├── three-way/
│   ├── sft-training/
│   ├── registered-distributions/
│   ├── dpo-dataset-selection/
│   ├── statistical-evaluation/
│   └── error-analysis/
├── scripts/                 # Experiment and publication CLI tools
├── src/
│   └── alignlab/
│       ├── data/            # Dataset preparation and selection
│       ├── evaluation/      # Evaluation and statistical analysis
│       ├── registry.py      # Model registry
│       ├── dashboard.py     # Dashboard artifact utilities
│       ├── lineage.py       # Model ancestry
│       └── experiment_tracker.py
├── tests/                   # Unit and integration tests
├── streamlit_app.py
├── requirements.txt
├── pyproject.toml
├── uv.lock
└── README.md
```

## Installation

### Requirements

- Python 3.12
- Git
- uv

Clone the repository:

```bash
git clone https://github.com/hamedhoney/alignlab.git
cd alignlab
```

Install the project dependencies:

```bash
uv python install 3.12
uv sync --all-groups
```

Run the dashboard:

```bash
uv run streamlit run streamlit_app.py
```

The dashboard does not require CUDA, GPU resources,
or remote model credentials.

## Usage

### Inspect the Model Registry

```bash
uv run python scripts/manage_registry.py list
```

Inspect the research adapter:

```bash
uv run python scripts/manage_registry.py show sft-research
```

Validate the registry:

```bash
uv run python scripts/manage_registry.py validate
```

Inspect model ancestry:

```bash
uv run python scripts/manage_registry.py lineage dpo-smoke
```

### Verify Model Provenance

```bash
uv run python scripts/check_model_provenance.py
```

### Generate Statistical Evaluation

```bash
uv run python scripts/statistical_evaluation.py \
  --iterations 10000 \
  --seed 42
```

### Generate Evaluation Error Analysis

```bash
uv run python scripts/analyze_evaluation_errors.py
```

### Stage a Frozen DPO Experiment

```bash
uv run python scripts/stage_frozen_dpo_experiment.py \
  --parent sft-research \
  --trial baseline
```

### Validate a Staged Experiment

```bash
uv run python scripts/validate_frozen_submission.py \
  --parent sft-research \
  --trial baseline
```

Staging and submission validation do not launch GPU training.

GPU execution requires explicit authorization through
the corresponding training workflow.

## CI/CD and Experiment Automation

AlignLab uses GitHub Actions for software validation,
experiment orchestration, artifact collection, and
model publication.

| Workflow | Responsibility |
|---|---|
| SFT profile training | Submit configurable SFT experiments |
| Collect SFT Training Results | Collect and publish training diagnostics |
| Publish SFT Adapter | Verify and publish model artifacts |
| Registered SFT distribution | Distribute verified adapters to Kaggle |
| Model registry validation | Validate model identities and lineage |
| Frozen DPO dataset preparation | Generate contamination-controlled selections |
| Frozen DPO staging | Build reproducible experiment notebooks |
| Frozen DPO training | Validate and authorize GPU submission |
| DPO diagnostics | Validate and analyze training reports |
| DPO comparison | Compare compatible hyperparameter experiments |
| Statistical Model Evaluation | Analyze paired benchmark predictions |
| Evaluation Error Analysis | Analyze scoring and model regressions |
| Dashboard CI | Validate the Streamlit application |
| Model Lineage CI | Validate ancestry and graph construction |
| Experiment Tracker CI | Validate artifact discovery and tracking |

[View GitHub Actions](https://github.com/hamedhoney/alignlab/actions)

### GPU Execution

Kaggle provides the GPU execution environment, while
GitHub Actions handles CPU-side experiment preparation,
validation, and orchestration.

This separates training workloads from the main
software-development and evaluation infrastructure.

GPU jobs require explicit authorization to avoid
unintended accelerator usage.

### Required Secrets

Remote training and publication workflows may require:

| Secret | Purpose |
|---|---|
| `KAGGLE_API_TOKEN` | Kaggle notebook submission and artifact access |
| `HF_TOKEN` | Authorized Hugging Face model access and publication |

Credentials should be configured through GitHub Actions
secrets or the appropriate private execution environment.

Never commit API tokens or authentication credentials.

## Testing and Software Quality

AlignLab uses automated tests covering:

- Dataset integrity and contamination detection.
- Model registry validation.
- Immutable model identity protection.
- Adapter provenance.
- Artifact fingerprint verification.
- DPO training audits.
- Policy and reference adapter behavior.
- Frozen dataset selection.
- Experiment staging and submission validation.
- Preference scoring.
- Statistical evaluation.
- Hyperparameter comparison.
- Error analysis.
- Dashboard artifact loading.
- Model lineage construction.
- Experiment tracking.

The project has expanded to more than 600 automated test
cases during development.

### Linting and Formatting

```bash
uv run ruff check .
uv run ruff format --check .
```

### Test Suite

```bash
uv run pytest
```

Tests that validate experiment logic use CPU-compatible
fixtures wherever possible.

Synthetic fixtures are used for software validation and
are not treated as actual model performance results.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.12 |
| Deep learning | PyTorch |
| Language models | Hugging Face Transformers |
| Parameter-efficient training | PEFT, LoRA, QLoRA |
| Preference optimization | TRL, DPO |
| Quantization | bitsandbytes, NF4 |
| Dataset processing | Hugging Face Datasets |
| GPU execution | Kaggle, NVIDIA Tesla T4 |
| Model distribution | Hugging Face Hub |
| Experiment orchestration | GitHub Actions |
| Package management | uv |
| Testing | pytest |
| Code quality | Ruff |
| Data analysis | NumPy, Pandas |
| Visualization | Plotly |
| Dashboard | Streamlit |
| Artifact integrity | SHA-256 |

## Research Questions

AlignLab investigates several practical questions in
language model post-training:

1. How does supervised fine-tuning dataset size affect
   training behavior and held-out model performance?

2. Under what conditions does DPO improve preference
   accuracy relative to supervised fine-tuning?

3. How sensitive are preference optimization outcomes
   to learning rate and beta?

4. How do response length and scoring methodology
   influence measured preference accuracy?

5. How does context truncation affect evaluation quality
   and computational efficiency?

6. Can reproducible model provenance and contamination
   controls improve confidence in alignment experiments?

7. How much observed model improvement can be distinguished
   from evaluation-sample uncertainty?

## Development Roadmap

### Implemented and Verified

- [x] QLoRA SFT training infrastructure
- [x] SFT smoke training
- [x] SFT pilot training
- [x] Research-scale SFT training
- [x] DPO smoke-test runtime validation
- [x] Model registry and lineage
- [x] Verified SFT adapter publication
- [x] Verified research adapter distribution
- [x] Historical three-way preference evaluation
- [x] Context-length sensitivity experiments
- [x] Benchmark identity recovery
- [x] Frozen research DPO dataset selection
- [x] Research-parent DPO notebook staging
- [x] Research-parent submission validation
- [x] Streamlit dashboard deployment

### Implemented Infrastructure

- [x] DPO hyperparameter sweep planning
- [x] Controlled GPU submission workflow
- [x] Offline DPO training diagnostics
- [x] Hyperparameter comparison engine
- [x] Paired statistical evaluation framework
- [x] Response-length and error analysis framework
- [x] Interactive model lineage explorer
- [x] Centralized experiment tracker

### Current Experiments

- [ ] Research-parent DPO baseline completion
- [ ] Baseline runtime integrity verification
- [ ] Remaining DPO hyperparameter trials
- [ ] Validation-based hyperparameter selection
- [ ] Final research adapter publication
- [ ] Independent held-out model comparison
- [ ] Publication of final statistical findings

### Future Research

- [ ] Multi-seed experiment aggregation
- [ ] Independent benchmark expansion
- [ ] Generation-based instruction-following evaluation
- [ ] Reward-model-based evaluation
- [ ] Semantic contamination detection
- [ ] Group Relative Policy Optimization (GRPO)
- [ ] Reinforcement learning with verifiable rewards
- [ ] Automated reward-function verification
- [ ] Additional model architectures
- [ ] Distributed training experiments

## Limitations

AlignLab is an experimental research platform rather than
a production language model service.

Current limitations include:

- Experiments primarily use a single base model family.
- Historical preference improvements are modest.
- Preference scoring does not establish open-ended
  instruction-following or generation quality.
- Different SFT validation datasets prevent direct
  statistical ranking of training profiles.
- Single-seed experiments do not quantify training variability.
- Exact-match contamination checks cannot rule out semantic
  overlap or base-model pretraining contamination.
- Logged gradient observations do not capture every
  optimizer step.
- Artifact hashes establish recorded consistency rather
  than independent cryptographic authentication.
- Kaggle dataset version pinning remains incomplete;
  runtime artifact verification is therefore essential.
- Research-parent DPO performance remains pending.

Negative results and methodological limitations are retained
as part of the experimental record.

## References

1. Hu, E. J., et al. (2022). LoRA: Low-Rank Adaptation
   of Large Language Models.
   [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)

2. Dettmers, T., et al. (2023). QLoRA: Efficient
   Finetuning of Quantized LLMs.
   [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)

3. Rafailov, R., et al. (2023). Direct Preference
   Optimization: Your Language Model is Secretly
   a Reward Model.
   [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)

4. Cui, G., et al. (2024). UltraFeedback: Boosting
   Language Models with Scaled AI Feedback.
   [arXiv:2310.01377](https://arxiv.org/abs/2310.01377)

5. Yang, A., et al. (2025). Qwen3 Technical Report.
   [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)

## Author

**Hamed Hani, Ph.D.**

Research and engineering interests include machine learning,
large language model alignment, computational modeling,
scientific computing, and reproducible AI systems.

- [GitHub](https://github.com/hamedhoney)
- [Hugging Face](https://huggingface.co/hamedready)
- [Kaggle](https://www.kaggle.com/hamedhani)

---

AlignLab combines LLM post-training research with
reproducible machine learning engineering, emphasizing
verified artifacts, controlled experiments, automated
testing, and transparent evaluation.
