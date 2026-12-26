#!/bin/bash
# run_all.sh — Run the complete RLHF pipeline end-to-end
#
# This script trains everything from scratch: SFT models, reward models,
# DPO alignment (2x2 experiment matrix), evaluation, plots, and demo.
#
# Hardware: Tested on NVIDIA RTX 4060 Laptop (8GB VRAM)
# Total time: ~4-5 hours for the full pipeline
#
# Usage:
#   bash run_all.sh              # full run (all phases)
#   bash run_all.sh --quick      # quick test with small sample counts
#   bash run_all.sh --phase 3    # start from a specific phase
#   bash run_all.sh --skip-demo  # skip the Gradio demo at the end

set -e  # exit on any error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# -- Parse arguments --
QUICK=false
START_PHASE=1
SKIP_DEMO=false
MAX_STEPS=-1
DPO_SAMPLES=""
RM_SAMPLES="--max_samples 5000"

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --quick)
            QUICK=true
            MAX_STEPS=100
            DPO_SAMPLES="--max_samples 500"
            RM_SAMPLES="--max_samples 1000"
            ;;
        --phase)
            START_PHASE="$2"
            shift
            ;;
        --skip-demo)
            SKIP_DEMO=true
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: bash run_all.sh [--quick] [--phase N] [--skip-demo]"
            exit 1
            ;;
    esac
    shift
done

# -- Helpers --
timestamp() { date +"%H:%M:%S"; }

banner() {
    echo ""
    echo "$(timestamp) ========================================"
    echo "$(timestamp)  $1"
    echo "$(timestamp) ========================================"
    echo ""
}

check_gpu() {
    python3 -c "
import torch
assert torch.cuda.is_available(), 'No CUDA GPU detected. Check your PyTorch + CUDA install.'
print(f'  GPU: {torch.cuda.get_device_name(0)}')
print(f'  VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
print(f'  PyTorch: {torch.__version__}')
print(f'  CUDA: {torch.version.cuda}')
"
}

# -- Pre-flight checks --
banner "RLHF Pipeline — Pre-flight Check"
echo "Working directory: $SCRIPT_DIR"
echo "Mode: $(if $QUICK; then echo 'QUICK TEST'; else echo 'FULL RUN'; fi)"
echo "Starting from: Phase $START_PHASE"
echo ""
check_gpu
echo ""


# ============================================================
#  PHASE 1: Supervised Fine-Tuning + Baseline Evaluation
# ============================================================
if [ "$START_PHASE" -le 1 ]; then
    banner "Phase 1 — Supervised Fine-Tuning (SFT)"

    echo "$(timestamp) [1/4] Fine-tuning GPT-2 on Alpaca..."
    python3 scripts/01_sft_finetune.py --model gpt2 --max_steps $MAX_STEPS

    echo ""
    echo "$(timestamp) [2/4] Fine-tuning Pythia-1B on Alpaca..."
    python3 scripts/01_sft_finetune.py --model pythia-1b --max_steps $MAX_STEPS

    echo ""
    echo "$(timestamp) [3/4] Evaluating GPT-2 SFT baseline..."
    python3 scripts/01_baseline_eval.py --model_path models/gpt2-sft --num_samples 20

    echo ""
    echo "$(timestamp) [4/4] Evaluating Pythia-1B SFT + generating comparison..."
    python3 scripts/01_baseline_eval.py --model_path models/gpt2-sft --compare models/pythia-1b-sft --num_samples 20

    banner "Phase 1 Complete"
fi


# ============================================================
#  PHASE 2: Reward Modeling
# ============================================================
if [ "$START_PHASE" -le 2 ]; then
    banner "Phase 2 — Reward Model Training"

    echo "$(timestamp) [1/4] Preprocessing HH-RLHF dataset..."
    python3 scripts/02_preprocess_hh_rlhf.py

    echo ""
    echo "$(timestamp) [2/4] Preprocessing HelpSteer2 dataset..."
    python3 scripts/02_preprocess_helpsteer2.py

    echo ""
    echo "$(timestamp) [3/4] Training reward model on HH-RLHF..."
    python3 scripts/02_train_reward_model.py --dataset hh-rlhf $RM_SAMPLES

    echo ""
    echo "$(timestamp) [4/4] Training reward model on HelpSteer2..."
    python3 scripts/02_train_reward_model.py --dataset helpsteer2 $RM_SAMPLES

    banner "Phase 2 Complete"
fi


# ============================================================
#  PHASE 3: DPO Alignment (2x2 experiment matrix)
# ============================================================
if [ "$START_PHASE" -le 3 ]; then
    banner "Phase 3 — DPO Alignment (4 experiments)"

    echo "$(timestamp) [1/4] GPT-2 + HH-RLHF..."
    python3 scripts/03_dpo_training.py --model gpt2 --dataset hh-rlhf $DPO_SAMPLES

    echo ""
    echo "$(timestamp) [2/4] GPT-2 + HelpSteer2..."
    python3 scripts/03_dpo_training.py --model gpt2 --dataset helpsteer2 $DPO_SAMPLES

    echo ""
    echo "$(timestamp) [3/4] Pythia-1B + HH-RLHF..."
    python3 scripts/03_dpo_training.py --model pythia-1b --dataset hh-rlhf $DPO_SAMPLES

    echo ""
    echo "$(timestamp) [4/4] Pythia-1B + HelpSteer2..."
    python3 scripts/03_dpo_training.py --model pythia-1b --dataset helpsteer2 $DPO_SAMPLES

    banner "Phase 3 Complete"
fi


# ============================================================
#  PHASE 4: Evaluation, Plots, and Demo
# ============================================================
if [ "$START_PHASE" -le 4 ]; then
    banner "Phase 4 — Evaluation & Analysis"

    echo "$(timestamp) [1/3] Running final evaluation across all models..."
    python3 scripts/04_evaluation.py --num_samples 20

    echo ""
    echo "$(timestamp) [2/3] Generating report plots..."
    python3 scripts/05_generate_plots.py

    if ! $SKIP_DEMO; then
        echo ""
        echo "$(timestamp) [3/3] Launching interactive demo..."
        echo "  Open http://localhost:7860 in your browser"
        echo "  Press Ctrl+C to stop the demo"
        python3 scripts/04_demo.py
    else
        echo ""
        echo "$(timestamp) [3/3] Skipping demo (--skip-demo flag set)"
        echo "  To run later: python3 scripts/04_demo.py"
    fi

    banner "Phase 4 Complete"
fi


# ============================================================
#  Summary
# ============================================================
banner "All Done!"
echo "Output locations:"
echo "  models/              — All trained model adapters (6 total)"
echo "  data/                — Preprocessed preference datasets"
echo "  outputs/             — Evaluation JSON, sample text files"
echo "  outputs/plots/       — All report figures (7 plots)"
echo ""
echo "Key files:"
echo "  outputs/phase4-evaluation-results.json  — Full metrics + win-rates"
echo "  outputs/phase4-comparison.txt           — Human-readable comparison"
echo "  outputs/plots/07_pipeline_overview.png  — Pipeline summary figure"
echo ""
echo "Next steps:"
echo "  python3 scripts/04_demo.py              — Launch interactive demo"
echo "  python3 scripts/05_generate_plots.py    — Regenerate plots"
echo ""
