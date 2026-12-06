# AlignLab

**An end-to-end LLM post-training research platform for supervised fine-tuning, preference optimization, reproducible experimentation, and statistically rigorous model evaluation.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E)
![Kaggle](https://img.shields.io/badge/Kaggle-GPU-20BEFF?logo=kaggle&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Ruff](https://img.shields.io/badge/Linting-Ruff-D7FF64)
![uv](https://img.shields.io/badge/Package%20Manager-uv-261230)
![CI](https://github.com/hamedhoney/alignlab/actions/workflows/ci.yml/badge.svg)

[Interactive Dashboard](https://alignlab.streamlit.app) |
[GitHub Actions](https://github.com/hamedhoney/alignlab/actions) |
[Hugging Face](https://huggingface.co/hamedready) |
[Kaggle](https://www.kaggle.com/hamedhani)

---

## Overview

AlignLab investigates how supervised fine-tuning (SFT), Direct Preference
Optimization (DPO), training hyperparameters, optimization budgets, and
training randomness influence language model preference-ranking performance.

Built around Qwen3-1.7B, the platform combines parameter-efficient
fine-tuning, GPU experiment orchestration, contamination-aware dataset
selection, model provenance, automated artifact verification, statistical
evaluation, and interactive research visualization.

Rather than treating benchmark improvements as the sole objective,
AlignLab emphasizes experimental validity, numerical stability,
reproducibility, and transparent reporting of both positive and
negative results.

## Research Highlights

| Component | Achievement |
|---|---|
| Supervised fine-tuning | 3 verified SFT training profiles |
| Research-scale SFT | 10,000 training examples |
| DPO experiments | 9 completed research experiments |
| Hyperparameter optimization | 6 controlled trials |
| Training budget analysis | 200 versus 500 optimizer steps |
| Reproducibility | 3 independent training seeds |
| Dataset provenance | Identical ordered dataset content verified across seeds |
| Model publication | 6 verified SFT and DPO adapters |
| Held-out evaluation | 5 models evaluated on 500 preference pairs |
| Statistical analysis | 10 paired comparisons with Holm correction |
| Experiment automation | GitHub Actions and Kaggle GPU orchestration |
| Research visualization | Interactive Streamlit dashboard |

## Key Findings

- Research-scale SFT increased held-out preference accuracy from
  **57.2% to 60.0%**.
- DPO hyperparameter experiments achieved validation reward accuracy
  between **70.5% and 72.5%**.
- Increasing the DPO training budget from 200 to 500 optimizer steps
  reduced validation reward accuracy by **2.5 percentage points**.
- Independent DPO training seeds produced validation reward accuracy
  ranging from **62.5% to 72.5%**.
- All three DPO adapters achieved held-out preference accuracy between
  **59.6% and 60.4%**.
- No pairwise held-out model comparison reached statistical significance
  after Holm correction.
- Reference-relative validation reward accuracy and absolute held-out
  preference accuracy produced inconsistent model rankings.

These results demonstrate the importance of controlled experiments,
multiple training seeds, independent evaluation, and statistical
uncertainty when assessing language model post-training methods.

---

## System Architecture

```mermaid
flowchart TD
    A[Pinned Qwen3 Base Model]
    B[Dataset Preparation]
    C[QLoRA Supervised Fine-Tuning]
    D[Verified SFT Adapter]
    E[Frozen Preference Dataset]
    F[Contamination Audit]
    G[DPO Experiment Staging]
    H[GPU Authorization]
    I[Kaggle GPU Training]
    J[Runtime Integrity Audit]
    K[Hyperparameter Selection]
    L[Training Budget Analysis]
    M[Multi-Seed Replication]
    N[Verified DPO Adapters]
    O[Hugging Face Publication]
    P[Model Registry]
    Q[Kaggle Distribution]
    R[Five-Model Held-Out Evaluation]
    S[Paired Statistical Analysis]
    T[Verified Research Artifacts]
    U[Streamlit Dashboard]

    A --> C
    B --> C
    C --> D
    B --> E
    E --> F
    D --> G
    F --> G
    G --> H
    H --> I
    I --> J
    J --> K
    K --> L
    K --> M
    M --> N
    D --> O
    N --> O
    O --> P
    P --> Q
    Q --> R
    A --> R
    R --> S
    K --> T
    L --> T
    M --> T
    S --> T
    T --> U
```

## Technical Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| Deep learning | PyTorch |
| Base model | Qwen3-1.7B |
| Model framework | Hugging Face Transformers |
| Parameter-efficient training | PEFT, LoRA, QLoRA |
| Preference optimization | TRL, DPO |
| Quantization | bitsandbytes, 4-bit NF4 |
| Mixed precision | FP16 |
| GPU execution | Kaggle Tesla T4 |
| Experiment orchestration | GitHub Actions |
| Model storage | Hugging Face Hub |
| GPU artifact distribution | Kaggle Datasets |
| Statistical analysis | NumPy, SciPy |
| Visualization | Streamlit, Plotly, Pandas |
| Dependency management | uv |
| Code quality | Ruff, pytest |

---

## Experimental Results

### 1. Supervised Fine-Tuning

Three SFT profiles support incremental development, runtime
verification, and research-scale experimentation.

| Profile | Training Examples | Validation Examples | Status |
|---|---:|---:|---|
| Smoke | 100 | 20 | Verified |
| Pilot | 2,000 | 200 | Verified |
| Research | 10,000 | 500 | Verified |

The research SFT adapter completed training, immutable model
publication, registry registration, and verified distribution.

#### SFT Training Performance

| Metric | Pilot | Research |
|---|---:|---:|
| Training examples | 2,000 | 10,000 |
| Optimizer steps | 250 | 1,250 |
| Training loss | 1.3231 | 1.2268 |
| Validation loss | 1.2312 | 1.1716 |
| Validation token accuracy | 68.29% | 69.38% |
| Validation perplexity | 3.425 | 3.227 |
| Runtime | 24.46 min | 117.50 min |

The research profile processed five times as many training examples
and achieved lower recorded validation loss.

Because the profiles use different validation datasets, these metrics
do not independently establish superiority on a common benchmark.

### 2. DPO Hyperparameter Optimization

Six controlled DPO experiments investigated learning-rate and beta
sensitivity using a verified research SFT parent.

All trials used:

- 2,000 frozen training preference pairs.
- 200 frozen validation preference pairs.
- 200 optimizer steps.
- Training seed 42.
- Identical parent adapter and base model revisions.
- Separate trainable policy and frozen reference adapters.
- Runtime integrity verification.

| Trial | Learning Rate | Beta | Reward Accuracy | Normalized Margin | Runtime |
|---|---:|---:|---:|---:|---:|
| baseline | 5e-6 | 0.10 | **72.50%** | 1.5708 | 44.85 min |
| lr-high | 2e-5 | 0.10 | 71.50% | 4.4257 | 46.04 min |
| beta-low | 1e-5 | 0.05 | 71.00% | 3.0428 | 47.13 min |
| lr-medium | 1e-5 | 0.10 | 70.50% | 2.7485 | 46.69 min |
| beta-medium | 1e-5 | 0.20 | 70.50% | 2.2868 | 41.11 min |
| beta-high | 1e-5 | 0.50 | 70.50% | 1.5604 | 47.66 min |

The baseline configuration was selected using validation reward
accuracy before examining the final held-out benchmark.

Raw DPO losses and reward margins are not directly comparable across
different beta values. Normalized margins are reported alongside
preference accuracy and computational cost.

The comparison pipeline also identifies Pareto-optimal configurations
and verifies experiment compatibility.

### 3. Training Budget Analysis

The selected baseline configuration was evaluated with an extended
500-step optimization budget.

| Metric | Baseline | Extended |
|---|---:|---:|
| Optimizer steps | 200 | 500 |
| Learning rate | 5e-6 | 5e-6 |
| Beta | 0.10 | 0.10 |
| Final reward accuracy | **72.50%** | 70.00% |
| Peak reward accuracy | **73.00%** | 72.00% |
| First peak step | 175 | 150 |
| Final reward margin | 0.1571 | 0.2982 |
| Runtime | 44.85 min | 114.39 min |
| Runtime integrity | Passed | Passed |

Increasing the optimization budget improved reward margins but
reduced final validation reward accuracy.

The extended experiment required approximately 2.55 times the
baseline runtime.

This illustrates that longer optimization and improved objective
values do not necessarily produce better preference-ranking accuracy.

The comparison is descriptive. Changing the optimization budget also
changes the learning-rate schedule and warmup duration.

### 4. Training Dynamics

Intermediate validation metrics were analyzed to investigate
optimization behavior and diminishing returns.

| Metric | Baseline | Extended |
|---|---:|---:|
| Peak accuracy | 73.00% | 72.00% |
| Peak evaluation steps | 175 | 150, 175 |
| Final accuracy | 72.50% | 70.00% |
| Peak-to-final decline | 0.50 pp | 2.00 pp |

The training diagnostics pipeline records:

- Training and validation DPO loss.
- Validation reward accuracy.
- Chosen and rejected reward statistics.
- Reward margins.
- Gradient norms.
- Mixed-precision loss scaling.
- Peak versus final validation performance.
- Scheduled checkpoint information.

The observed accuracy decline is consistent with diminishing
optimization returns but does not independently establish overfitting.

### 5. Multi-Seed Reproducibility

The selected 200-step DPO configuration was replicated using
training seeds 123 and 456.

The dataset selection seed remained fixed at 42.

| Seed | Reward Accuracy | Reward Margin | Runtime |
|---:|---:|---:|---:|
| 42 | 72.50% | 0.1571 | 44.85 min |
| 123 | 72.00% | 0.1606 | 47.89 min |
| 456 | 62.50% | 0.1281 | 43.71 min |

| Reproducibility Statistic | Value |
|---|---:|
| Independent training seeds | 3 |
| Mean validation reward accuracy | 69.00% |
| Sample standard deviation | 5.63 pp |
| Accuracy range | 10.00 pp |

All three adapters passed an ordered dataset-content audit covering:

- Training prompt hashes.
- Training record hashes.
- Training response hashes.
- Validation prompt hashes.
- Validation record hashes.
- Validation response hashes.

The audit confirmed identical recorded dataset content and ordering
across all three training seeds.

The observed variability demonstrates the limitations of drawing
strong conclusions from single-seed optimization experiments.

Three seeds provide a preliminary descriptive estimate of training
variability, not a definitive characterization of its distribution.

---

## Held-Out Model Evaluation

### Evaluation Protocol

The final evaluation compares five model variants on the same
contamination-audited preference benchmark.

| Parameter | Configuration |
|---|---|
| Benchmark | ultrafeedback-clean-v1 |
| Held-out preference pairs | 500 |
| Maximum context length | 2,048 tokens |
| Primary metric | Mean-token conditional log-probability accuracy |
| Secondary metric | Total conditional log-probability accuracy |
| Quantization | 4-bit NF4 |
| Compute precision | FP16 |
| Truncated preference pairs | 0 |
| Model-pair evaluations | 2,500 |
| Completion scoring passes | 5,000 |
| GPU | Tesla T4 |

All model variants use identical benchmark examples and scoring
protocols.

Mounted adapters are verified against their registered model
identities before inference.

The evaluation retains per-example scores and record identities
for paired statistical analysis.

### Final Results

| Model | Accuracy | 95% CI | Change vs. Base |
|---|---:|---:|---:|
| Qwen3-1.7B base | 57.20% | 52.8–61.8% | — |
| Research SFT | 60.00% | 55.6–64.2% | +2.80 pp |
| DPO seed 42 | 59.60% | 55.2–64.0% | +2.40 pp |
| DPO seed 123 | 59.60% | 55.2–64.0% | +2.40 pp |
| DPO seed 456 | 60.40% | 56.2–64.6% | +3.20 pp |

All five models completed the evaluation successfully.

The mean held-out preference accuracy across the three DPO
adapters was 59.87%.

The observed point estimates do not demonstrate a consistent
improvement from DPO over research SFT.

### Statistical Analysis

The evaluation pipeline implements:

- Per-model bootstrap confidence intervals.
- Paired bootstrap confidence intervals for accuracy differences.
- 10,000 bootstrap iterations.
- Exact McNemar tests.
- Holm multiple-comparison correction.
- Per-example paired correctness analysis.
- Context truncation sensitivity analysis.

| Comparison | Accuracy Difference | Holm-adjusted p |
|---|---:|---:|
| SFT vs. Base | +2.80 pp | 1.0000 |
| DPO 42 vs. Base | +2.40 pp | 1.0000 |
| DPO 123 vs. Base | +2.40 pp | 1.0000 |
| DPO 456 vs. Base | +3.20 pp | 0.9703 |
| DPO 42 vs. SFT | -0.40 pp | 1.0000 |
| DPO 123 vs. SFT | -0.40 pp | 1.0000 |
| DPO 456 vs. SFT | +0.40 pp | 1.0000 |
| DPO 123 vs. DPO 42 | 0.00 pp | 1.0000 |
| DPO 456 vs. DPO 42 | +0.80 pp | 1.0000 |
| DPO 456 vs. DPO 123 | +0.80 pp | 1.0000 |

None of the ten comparisons reached statistical significance
after multiple-comparison correction.

A lack of statistical significance does not establish model
equivalence.

### Validation Versus Held-Out Performance

| Seed | Validation Reward Accuracy | Held-Out Preference Accuracy |
|---:|---:|---:|
| 42 | 72.50% | 59.60% |
| 123 | 72.00% | 59.60% |
| 456 | 62.50% | 60.40% |
| Mean | 69.00% | 59.87% |
| Sample SD | 5.63 pp | 0.46 pp |

The validation metric measures reference-relative DPO preference
performance, whereas the held-out metric measures absolute
conditional likelihood ranking.

The two metrics produce inconsistent model rankings and should
not be interpreted as interchangeable measures of generalization.

The held-out benchmark was excluded from hyperparameter selection
and was not used to retrospectively select a training seed.

[View the final statistical report](results/five-model/47616685391-1/statistics.md)

---

## Model Registry and Provenance

AlignLab maintains a structured model registry containing pinned
base-model identities, verified adapters, immutable revisions,
training dataset fingerprints, and parent-child relationships.

```mermaid
flowchart TD
    A[Qwen3-1.7B Base]
    A --> B[SFT Smoke]
    A --> C[SFT Pilot]
    A --> D[SFT Research]
    D --> E[DPO Seed 42]
    D --> F[DPO Seed 123]
    D --> G[DPO Seed 456]
```

### Research Model Artifacts

| Model | Experiment ID | Artifact |
|---|---|---|
| Research SFT | sft-74e954183e67 | [Hugging Face](https://huggingface.co/hamedready/alignlab-qwen3-1.7b-sft-research/tree/7ab2a5223a6cb1c6a8d95a35be7d23c34d7904ac) |
| DPO seed 42 | dpo-31621bbe138c | [Hugging Face](https://huggingface.co/hamedready/alignlab-qwen3-1.7b-dpo-research-seed-42/tree/c8fa2fd1fb7b02e4eda8762c23972663991daab0) |
| DPO seed 123 | dpo-dac7504cd5ac | [Hugging Face](https://huggingface.co/hamedready/alignlab-qwen3-1.7b-dpo-research-seed-123/tree/fd0442cc4dc49cc7b38d9520d590fc83c383b6fe) |
| DPO seed 456 | dpo-a6dc6a21751f | [Hugging Face](https://huggingface.co/hamedready/alignlab-qwen3-1.7b-dpo-research-seed-456/tree/1094f330eaeedf7858f947456441c92041549f14) |

Some model repositories and Kaggle datasets are private and require
authorized access.

### Verification Pipeline

Every verified research adapter is associated with:

- Immutable base-model revision.
- Adapter SHA-256 fingerprint.
- Experiment manifest fingerprint.
- Training and validation dataset manifests.
- Training configuration.
- Parent model identity.
- Parent-child lineage verification.
- Local and remote artifact verification.
- Kaggle distribution verification.

The registry rejects attempts to replace previously verified model
identities with incompatible publication metadata.

### Dataset Integrity

Dataset integrity controls include:

- Pinned dataset revisions.
- Deterministic dataset selection.
- Prompt, record, and response hashing.
- Frozen selection fingerprints.
- Training-validation overlap detection.
- Held-out benchmark contamination checks.
- Cross-seed dataset-content equivalence verification.

Exact-match contamination audits do not exclude semantic duplication
or contamination during base-model pretraining.

---

## Experiment Orchestration

GitHub Actions automates the experiment lifecycle while Kaggle
provides GPU execution.

```mermaid
flowchart LR
    A[Experiment Configuration]
    B[CPU Staging]
    C[Integrity Validation]
    D[GPU Authorization]
    E[Kaggle Execution]
    F[Result Collection]
    G[Runtime Verification]
    H[Artifact Publication]
    I[Model Registry]
    J[Dashboard]

    A --> B --> C --> D --> E
    E --> F --> G --> H --> I --> J
```

### Core Workflows

| Workflow | Purpose |
|---|---|
| train-sft-profile | Configurable SFT training |
| prepare-dpo-dataset | Frozen preference dataset selection |
| stage-frozen-dpo-experiment | Reproducible DPO staging |
| train-frozen-dpo-experiment | Authorized DPO GPU submission |
| collect-frozen-dpo-results | Verified DPO result collection |
| dpo-comparison | Hyperparameter ranking and Pareto analysis |
| train-dpo-profile | Extended optimization-budget experiments |
| dpo-dynamics | Training dynamics analysis |
| stage-dpo-replication | Independent training-seed staging |
| train-dpo-replication | Multi-seed GPU submission |
| collect-dpo-replication | Reproducibility analysis |
| publish-dpo-seeds | Verified Hugging Face publication |
| register-dpo-seeds | Registry and dataset-content verification |
| distribute-registered-adapter | Verified Kaggle distribution |
| stage-five-model-evaluation | Held-out evaluation staging |
| run-five-model-evaluation | GPU inference |
| collect-five-model-evaluation | Result verification and paired statistics |

GPU submission requires explicit authorization.

Training, collection, publication, and evaluation are separate
operations, allowing CPU-only verification without consuming
additional GPU resources.

---

## Interactive Dashboard

[Launch AlignLab Dashboard](https://alignlab.streamlit.app)

The Streamlit application provides interactive access to model
lineage, experiment tracking, and research results.

### Research Results

- Five-model held-out evaluation.
- Preference accuracy and confidence intervals.
- Paired statistical comparisons.
- Hyperparameter sweep rankings.
- Pareto-optimal configurations.
- Training and validation learning curves.
- Gradient and reward diagnostics.
- Training-budget comparisons.
- Multi-seed reproducibility.
- Model provenance and dataset integrity.

The dashboard reads collected research artifacts from the repository
rather than relying on hardcoded experimental metrics.

---

## Repository Structure

```text
alignlab/
├── .github/
│   └── workflows/          # CI and experiment orchestration
├── configs/                # Model registry and experiment configs
├── notebooks/
│   ├── 01_qlora_finetuning.ipynb
│   ├── 02_model_evaluation.ipynb
│   ├── 03_dpo_training.ipynb
│   ├── 04_three_way_evaluation.ipynb
│   └── 05_grpo_training.ipynb
├── pages/                  # Streamlit dashboard pages
├── results/
│   ├── sft-training/
│   ├── dpo-experiments/
│   ├── dpo-comparison/
│   ├── dpo-profiles/
│   ├── dpo-dynamics/
│   ├── dpo-replications/
│   ├── dpo-seed-provenance/
│   ├── registered-distributions/
│   └── five-model/
├── scripts/                # Experiment and artifact automation
├── src/
│   └── alignlab/           # Core research library
├── tests/                  # Unit and regression tests
├── streamlit_app.py
├── requirements.txt
├── pyproject.toml
├── uv.lock
└── README.md
```

## Installation

```bash
git clone https://github.com/hamedhoney/alignlab.git
cd alignlab

uv python install 3.12
uv sync --all-groups
```

### Code Quality

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

The repository includes automated GitHub Actions validation for
core research modules, experiment compatibility, provenance,
model registry integrity, and dashboard functionality.

### Run the Dashboard

```bash
uv run streamlit run streamlit_app.py
```

### Validate the Model Registry

```bash
uv run python scripts/manage_registry.py validate
```

### Reproduce Hyperparameter Analysis

```bash
uv run python scripts/compare_dpo_experiments.py \
  --parent sft-research \
  --require-complete \
  --output results/dpo-comparison/sft-research
```

### GPU Experiment Execution

GPU training and evaluation are orchestrated through GitHub Actions
and Kaggle.

Configure the following repository secrets for authorized execution:

| Secret | Purpose |
|---|---|
| KAGGLE_API_TOKEN | Kaggle notebook submission and artifact retrieval |
| HF_TOKEN | Verified model publication and private artifact access |

Credentials are not embedded in notebook source code or committed
to the repository.

---

## Research Artifacts

| Artifact | Location |
|---|---|
| SFT training diagnostics | [results/sft-training](results/sft-training) |
| DPO experiment results | [results/dpo-experiments](results/dpo-experiments) |
| Hyperparameter comparison | [results/dpo-comparison](results/dpo-comparison) |
| Training budget analysis | [results/dpo-profiles](results/dpo-profiles) |
| Training dynamics | [results/dpo-dynamics](results/dpo-dynamics) |
| Multi-seed comparison | [results/dpo-replications](results/dpo-replications) |
| Dataset-content audit | [results/dpo-seed-provenance](results/dpo-seed-provenance) |
| Model distributions | [results/registered-distributions](results/registered-distributions) |
| Held-out evaluation | [results/five-model](results/five-model) |

The repository retains structured experiment configurations,
diagnostics, evaluation outputs, verification reports, and
statistical summaries to support reproducible offline analysis.

---

## Limitations

- Experiments are conducted using a single 1.7B-parameter model family.
- DPO hyperparameter trials use a relatively small preference dataset.
- Three independent training seeds provide limited evidence about
  training variability.
- Validation reward accuracy and absolute held-out preference
  accuracy measure different quantities.
- Conditional likelihood ranking is not equivalent to human-assessed
  generation quality.
- The 500-pair benchmark limits statistical power.
- Bootstrap intervals condition on the trained models and assume
  independent benchmark pairs.
- Exact-match contamination audits cannot exclude semantic overlap
  or base-model pretraining contamination.
- Training-budget comparisons also change the learning-rate schedule.
- Quantized inference may differ from full-precision inference.
- Automatic remote checkpoint recovery remains deferred.
- No statistically significant improvement over the base or SFT
  model was established in the final paired comparisons.

## Roadmap

### Completed

- [x] Parameter-efficient supervised fine-tuning
- [x] Verified SFT adapter publication
- [x] Direct Preference Optimization
- [x] Frozen preference dataset selection
- [x] Dataset contamination audits
- [x] DPO hyperparameter optimization
- [x] Extended training-budget experiments
- [x] Training dynamics analysis
- [x] Multi-seed reproducibility
- [x] Verified DPO adapter publication
- [x] Model registry integration
- [x] Verified Kaggle adapter distribution
- [x] Five-model held-out evaluation
- [x] Paired bootstrap confidence intervals
- [x] Exact McNemar tests
- [x] Holm multiple-comparison correction

### Current Development

- [ ] Research dashboard deployment validation
- [ ] Consolidated research findings report
- [ ] Expanded automated evaluation regression coverage

### Future Research

- [ ] Group Relative Policy Optimization (GRPO)
- [ ] Verifiable reward functions
- [ ] Mathematical reasoning evaluation
- [ ] SFT versus DPO versus GRPO comparison
- [ ] Larger preference optimization datasets
- [ ] Expanded multi-seed experiments
- [ ] Additional model families
- [ ] Generation-based evaluation
- [ ] Automated remote checkpoint recovery
- [ ] Training efficiency and inference benchmarking

---

## Research Conclusion

AlignLab demonstrates a reproducible approach to language model
post-training that integrates controlled experimentation,
model provenance, automated GPU orchestration, and statistical
evaluation.

The completed experiments show that improvements in training
objectives and reference-relative validation metrics do not
necessarily translate into improvements on independent preference
benchmarks.

The platform provides a foundation for investigating more advanced
alignment methods while preserving experimental transparency,
artifact integrity, and reproducibility.

## Author

**Hamed Hani, Ph.D.**

Research interests include machine learning, language model
post-training, computational modeling, scientific computing,
and reproducible AI engineering.

[GitHub](https://github.com/hamedhoney) |
[Hugging Face](https://huggingface.co/hamedready) |
[Kaggle](https://www.kaggle.com/hamedhani)
