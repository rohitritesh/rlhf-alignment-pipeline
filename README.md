# RLHF Pipeline

A complete Reinforcement Learning from Human Feedback (RLHF) pipeline built from scratch. This project fine-tunes open-source LLMs with supervised instruction tuning, trains reward models on human preference datasets, and aligns models using Direct Preference Optimisation (DPO).

![Pipeline Overview](outputs/plots/07_pipeline_overview.png)

---

## Table of Contents

- [Project Overview](#-project-overview)
- [Repository Structure](#-repository-structure)
- [Hardware & Environment](#-hardware--environment)
- [Quick Start](#-quick-start)
- [Pipeline Walkthrough](#-pipeline-walkthrough)
  - [Phase 1: Supervised Fine-Tuning](#phase-1-supervised-fine-tuning-sft)
  - [Phase 2: Reward Modelling](#phase-2-reward-modelling)
  - [Phase 3: DPO Alignment](#phase-3-dpo-alignment)
  - [Phase 4: Evaluation & Demo](#phase-4-evaluation--demo)
- [Experiment Design](#-experiment-design)
- [Results](#-results)
- [Hyperparameter Reference](#-hyperparameter-reference)
- [Interactive Demo](#-interactive-demo)
- [References](#-references)

---

## Project Overview

This project implements the full InstructGPT-style pipeline (Ouyang et al., 2022) at a scale that fits on consumer hardware:

1. **Supervised Fine-Tuning (SFT)** — Teach base LLMs to follow instructions using the Stanford Alpaca dataset (52K examples)
2. **Reward Modelling** — Train models to predict human preferences using two distinct preference datasets
3. **DPO Alignment** — Align the SFT models using Direct Preference Optimisation, a simpler alternative to PPO-based RLHF that needs no separate RL loop (Rafailov et al., 2023)
4. **Evaluation** — Compare all model variants using automated metrics and pairwise win-rates

The key experimental variable is a **2×2 design**: two base models (GPT-2 124M, Pythia-1B) crossed with two preference datasets (HH-RLHF, HelpSteer2), yielding four DPO experiments and six total models to compare.

---

## Repository Structure

```
RLHF/
├── scripts/                          # All executable Python scripts
│   ├── 01_sft_finetune.py            # Phase 1: LoRA/QLoRA fine-tuning on Alpaca
│   ├── 01_baseline_eval.py           # Phase 1: Perplexity, diversity, sample generation
│   ├── 02_preprocess_hh_rlhf.py      # Phase 2: Anthropic HH-RLHF → preference pairs
│   ├── 02_preprocess_helpsteer2.py    # Phase 2: NVIDIA HelpSteer2 → preference pairs
│   ├── 02_train_reward_model.py       # Phase 2: Bradley-Terry reward model training
│   ├── 03_dpo_training.py             # Phase 3: DPO alignment (4 experiments)
│   ├── 04_evaluation.py               # Phase 4: Final cross-model comparison
│   ├── 04_demo.py                     # Phase 4: Gradio interactive demo
│   └── 05_generate_plots.py           # Generate all report figures
│
├── outputs/                           # Evaluation results and training logs
│   ├── plots/                         # Publication-quality figures (300 DPI)
│   ├── phase4-evaluation-results.json # Full metrics + win-rates
│   ├── phase4-comparison.txt          # Human-readable comparison
│   ├── *-sft-log.json                 # SFT training curves
│   ├── *-dpo-*-log.json              # DPO training curves
│   ├── reward-model-*-log.json       # Reward model training logs
│   └── *-final-samples.txt           # Generated text samples per model
│
├── models/                            # Trained adapters (not in git, ~2GB total)
├── data/                              # Preprocessed datasets (not in git)
│
├── run_all.sh                         # One-command full pipeline runner
├── requirements.txt                   # Python dependencies
├── .gitignore
└── README.md
```

---

## Hardware & Environment

| Component | Specification |
|-----------|--------------|
| **GPU** | NVIDIA RTX 4060 Laptop (8 GB VRAM) |
| **RAM** | 16 GB system memory |
| **OS** | Ubuntu 22.04 / Windows with WSL2 |
| **Python** | 3.10+ |
| **PyTorch** | 2.6.0 (CUDA 12.6) |
| **Key Libraries** | Transformers, TRL, PEFT, bitsandbytes |

Peak VRAM usage: ~2.5 GB for GPT-2 (fp16 + LoRA), ~5.5 GB for Pythia-1B (4-bit QLoRA).

---

## Quick Start

### 1. Clone and set up the environment

```bash
git clone https://github.com/rohitritesh/rlhf-alignment-pipeline.git
cd rlhf-alignment-pipeline

python -m venv rlhf_env
source rlhf_env/bin/activate  # Linux/Mac
# rlhf_env\Scripts\activate   # Windows
```

### 2. Install PyTorch with CUDA 12.6

```bash
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu126
```

### 3. Install remaining dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify GPU access

```bash
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"
```

### 5. Run the full pipeline

```bash
# Full run (~4-5 hours total)
bash run_all.sh

# Quick test run (~20 minutes, small sample counts)
bash run_all.sh --quick

# Start from a specific phase (e.g. skip SFT if already trained)
bash run_all.sh --phase 3
```

Or run individual phases manually — see the [Pipeline Walkthrough](#-pipeline-walkthrough) below.

---

## Pipeline Walkthrough

### Phase 1: Supervised Fine-Tuning (SFT)

Fine-tunes two base models on the Stanford Alpaca instruction dataset using parameter-efficient LoRA adapters.

| Model | Parameters | Method | VRAM | Training Time |
|-------|-----------|--------|------|---------------|
| GPT-2 | 124M | fp16 + LoRA (rank 16) | ~2.5 GB | ~116 min |
| Pythia-1B | 1B | 4-bit QLoRA (NF4) | ~5.5 GB | ~46 min |

```bash
# Train both models
python scripts/01_sft_finetune.py --model gpt2
python scripts/01_sft_finetune.py --model pythia-1b

# Evaluate and compare
python scripts/01_baseline_eval.py --model_path models/gpt2-sft --compare models/pythia-1b-sft
```

![SFT Training Curves](outputs/plots/01_sft_training_curves.png)

Both models show smooth convergence. GPT-2 trains for ~9,000 steps (3 epochs over 52K examples), while Pythia-1B with QLoRA converges faster at ~1,500 steps. The eval loss tracks the train loss closely, indicating no overfitting.

![SFT Baseline Comparison](outputs/plots/02_sft_baseline_comparison.png)

---

### Phase 2: Reward Modelling

Trains reward models on two human preference datasets to learn what makes a good response.

| Dataset | Source | Preference Signal | Processed Pairs |
|---------|--------|-------------------|----------------|
| **HH-RLHF** | Anthropic (Bai et al., 2022) | Human-chosen vs rejected | ~160K |
| **HelpSteer2** | NVIDIA (Wang et al., 2023) | Multi-dimensional scores → paired | ~5K (filtered) |

The reward model uses GPT-2 as a backbone with a scalar classification head, trained with LoRA in bf16 precision.

```bash
# Preprocess both datasets
python scripts/02_preprocess_hh_rlhf.py
python scripts/02_preprocess_helpsteer2.py

# Train reward models
python scripts/02_train_reward_model.py --dataset hh-rlhf
python scripts/02_train_reward_model.py --dataset helpsteer2
```

![Reward Model Training](outputs/plots/03_reward_model_training.png)

**HelpSteer2 preprocessing note:** Unlike HH-RLHF which provides explicit chosen/rejected pairs, HelpSteer2 rates responses on a 0–4 scale across five dimensions (helpfulness, correctness, coherence, complexity, verbosity). We convert these to preference pairs by grouping responses per prompt and selecting the highest- vs lowest-scored, requiring a minimum score gap of 1.0 for clear training signal.

---

### Phase 3: DPO Alignment

Direct Preference Optimisation (Rafailov et al., 2023) aligns the SFT models directly on preference data without needing a separate RL loop. DPO treats the language model itself as an implicit reward model, making it much simpler and more stable than PPO — and critically, it only needs two models in memory instead of four, which is essential for 8 GB VRAM.

**2×2 Experiment Matrix:**

|  | HH-RLHF | HelpSteer2 |
|--|---------|------------|
| **GPT-2 SFT** | Experiment 1 (~8 min) | Experiment 2 (~12 min) |
| **Pythia-1B SFT** | Experiment 3 (~26 min) | Experiment 4 (~40 min) |

```bash
python scripts/03_dpo_training.py --model gpt2     --dataset hh-rlhf
python scripts/03_dpo_training.py --model gpt2     --dataset helpsteer2
python scripts/03_dpo_training.py --model pythia-1b --dataset hh-rlhf
python scripts/03_dpo_training.py --model pythia-1b --dataset helpsteer2
```

![DPO Training Curves](outputs/plots/04_dpo_training_curves.png)

![DPO Reward Margins](outputs/plots/05_dpo_reward_margins.png)

The reward margins plot shows how the gap between chosen and rejected responses evolves during DPO training. A positive and increasing margin means the model is learning to prefer the chosen responses — exactly what we want.

---

### Phase 4: Evaluation & Demo

Evaluates all six models (2 SFT baselines + 4 DPO variants) on the same set of 20 diverse prompts, then computes automated metrics. Pairwise win-rates use the first 10 prompts.

```bash
# Run full evaluation
python scripts/04_evaluation.py

# Generate plots from all logs
python scripts/05_generate_plots.py

# Launch interactive demo
python scripts/04_demo.py
```

---

## Results

Pairwise comparison of each DPO model with its own SFT baseline, on 10 prompts:

| Baseline vs DPO model | Baseline wins | DPO wins | Ties |
|---|:---:|:---:|:---:|
| GPT-2 vs DPO (HH-RLHF) | 100% | 0% | 0% |
| GPT-2 vs DPO (HelpSteer2) | 30% | 70% | 0% |
| Pythia-1B vs DPO (HH-RLHF) | 70% | 30% | 0% |
| Pythia-1B vs DPO (HelpSteer2) | 80% | 10% | 10% |

**DPO scored below its baseline in three of the four comparisons.** The score is a simple proxy (response length x word variety), not human preference, and the reward models reached only about 53% accuracy. The results do not show a general improvement. A stronger reward model, or human or LLM-as-judge evaluation, would be the next step.

---

## Experiment Design

**Independent Variables:**
1. **Base model scale** — GPT-2 (124M params) vs Pythia-1B (1B params)
2. **Preference dataset** — Anthropic HH-RLHF vs NVIDIA HelpSteer2

**Dependent Variables (Metrics):**
- **Perplexity** — Fluency on held-out Alpaca data (lower is better)
- **Distinct-1 / Distinct-2** — Vocabulary diversity (higher is better)
- **Average response length** — RLHF models tend to become more verbose
- **Pairwise win-rate** — Head-to-head comparison using a quality proxy

**Controls:**
All models share the same LoRA configuration (rank 16, alpha 32), evaluation prompts, generation parameters (temperature 0.7, top-p 0.9), and random seeds.

---

## Hyperparameter Reference

### SFT (Phase 1)

| Parameter | Value | Justification |
|-----------|-------|---------------|
| LoRA rank | 16 | Hu et al. (2021): rank 4–16 captures most task-specific information |
| LoRA alpha | 32 | Standard scaling (alpha/rank = 2.0) |
| Learning rate | 2e-4 | Standard for LoRA; higher than full fine-tuning due to smaller param count |
| Epochs | 3 | Sufficient for convergence on 52K Alpaca examples without overfitting |
| Effective batch size | 16 | batch_size=4 × grad_accum=4; stable on 8 GB VRAM |
| Optimiser | Paged AdamW 8-bit | Saves ~1 GB optimizer states vs standard AdamW |
| Precision | fp16 / NF4 (QLoRA) | Halves activation memory; NF4 for Pythia-1B to fit in VRAM |
| Scheduler | Cosine | Smooth decay to minimum LR |

### DPO (Phase 3)

| Parameter | Value | Justification |
|-----------|-------|---------------|
| Beta (β) | 0.1 | Controls KL penalty; default from Rafailov et al. (2023) |
| Learning rate | 5e-5 | Lower than SFT to avoid catastrophic forgetting |
| Epochs | 1 | DPO converges quickly; more epochs risk overfitting preferences |
| Max sequence length | 256 | Captures most of the response quality signal |
| Precision | bf16 | Same exponent range as fp32, avoids NaN issues during DPO |

---

## Interactive Demo

The Gradio demo lets you chat with any trained model and compare outputs side by side.

```bash
python scripts/04_demo.py
# Opens at http://localhost:7860

python scripts/04_demo.py --share  # Create a public link
```

**Features:**
- Single-model chat with adjustable temperature and max tokens
- Side-by-side comparison of any two models on the same prompt
- All 6 models available (2 SFT baselines + 4 DPO variants)

---

## References

1. Ouyang, L., Wu, J., Jiang, X. et al. (2022). "Training language models to follow instructions with human feedback." *arXiv:2203.02155*
2. Hu, E. J., et al. (2021). "LoRA: Low-Rank Adaptation of Large Language Models." *arXiv:2106.09685*
3. Dettmers, T., et al. (2023). "QLoRA: Efficient Finetuning of Quantized LLMs." *arXiv:2305.14314*
4. Rafailov, R., et al. (2023). "Direct Preference Optimization: Your Language Model is Secretly a Reward Model." *NeurIPS 2023*
5. Taori, R., et al. (2023). "Stanford Alpaca: An Instruction-following LLaMA Model." *GitHub*
6. Bai, Y., et al. (2022). "Training a Helpful and Harmless Assistant with RLHF." *arXiv:2204.05862*
7. Wang, Z., et al. (2023). "HelpSteer2: Open-source dataset for training top-performing reward models." *NVIDIA Technical Report*
8. Li, J., et al. (2016). "A Diversity-Promoting Objective Function for Neural Conversation Models." *NAACL*

---

Built by Rohit Ritesh Maini.
