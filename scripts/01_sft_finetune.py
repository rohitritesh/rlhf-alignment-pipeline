#!/usr/bin/env python3
"""
Phase 1: Supervised Fine-Tuning (SFT) with LoRA
RLHF Pipeline

PURPOSE:
    Fine-tune base LLMs (GPT-2, Pythia-1B) on the Stanford Alpaca instruction
    dataset using LoRA adapters, producing a baseline instruction-following model.

WHY THESE MODELS:
    - GPT-2 (124M params): Small enough to train quickly (~30 min on RTX 4060),
      serves as a lightweight baseline to demonstrate the full pipeline.
    - Pythia-1B (1B params): Larger model from EleutherAI's suite, provides a
      meaningful comparison point. With QLoRA (4-bit quantization), it fits
      comfortably in 8GB VRAM while delivering noticeably better generation.

WHY ALPACA:
    Stanford Alpaca contains ~52K instruction-response pairs generated from
    text-davinci-003. It is widely used in SFT research (Taori et al., 2023),
    making our results comparable to prior work. The dataset covers diverse
    tasks: QA, summarisation, creative writing, and coding, giving the model
    broad instruction-following ability.

HARDWARE TARGET:
    NVIDIA RTX 4060 Laptop (8GB VRAM)
    - GPT-2: fp16, LoRA rank 16 → ~2.5 GB VRAM peak
    - Pythia-1B: 4-bit QLoRA, rank 16 → ~5.5 GB VRAM peak

HYPERPARAMETER JUSTIFICATIONS (documented inline):
    Each hyperparameter choice is annotated with the reasoning and relevant
    literature references. See inline comments marked with [HP-JUSTIFICATION].

USAGE:
    # Fine-tune GPT-2 (fast, ~30 min)
    python 01_sft_finetune.py --model gpt2

    # Fine-tune Pythia-1B with QLoRA (slower, ~90 min)
    python 01_sft_finetune.py --model pythia-1b

    # Custom settings
    python 01_sft_finetune.py --model gpt2 --epochs 3 --batch_size 4 --lr 2e-4

OUTPUTS:
    models/<model_name>-sft/         (LoRA adapter weights + tokenizer)
    outputs/<model_name>-sft-log.json (Training loss log per step)

REFERENCES:
    [1] Hu et al. (2021). "LoRA: Low-Rank Adaptation of Large Language Models."
        arXiv:2106.09685. Foundation for parameter-efficient fine-tuning.
    [2] Dettmers et al. (2023). "QLoRA: Efficient Finetuning of Quantized LLMs."
        arXiv:2305.14314. Enables 4-bit quantization for large models on consumer GPUs.
    [3] Taori et al. (2023). "Stanford Alpaca: An Instruction-following LLaMA Model."
        github.com/tatsu-lab/stanford_alpaca — The SFT dataset we use.
    [4] Ouyang et al. (2022). "Training language models to follow instructions
        with human feedback." arXiv:2203.02155. The InstructGPT paper that
        established the SFT -> RM -> RLHF pipeline.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTTrainer, SFTConfig

# Configuration

MODEL_REGISTRY = {
    "gpt2": {
        "model_id": "gpt2",
        "description": "GPT-2 Small (124M params) — fast baseline",
        "use_4bit": False,
        "max_seq_length": 512,
    },
    "pythia-1b": {
        "model_id": "EleutherAI/pythia-1b",
        "description": "Pythia 1B — stronger baseline with QLoRA",
        "use_4bit": True,
        "max_seq_length": 512,
    },
}

# [HP-JUSTIFICATION] LoRA Configuration
# rank=16: Hu et al. (2021) showed rank 4-16 captures most task-specific
# information. We use 16 as a balance between expressiveness and efficiency.
# lora_alpha=32: Standard scaling factor (alpha/rank = 2.0), following
# the original LoRA paper's recommendation.
# lora_dropout=0.05: Light dropout for regularisation without hurting
# convergence on the relatively clean Alpaca dataset.
LORA_CONFIG = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": TaskType.CAUSAL_LM,
}


def get_lora_target_modules(model_name: str) -> list:
    """Return the correct LoRA target module names for each architecture."""
    if model_name == "gpt2":
        return ["c_attn", "c_proj"]
    elif model_name == "pythia-1b":
        return ["query_key_value", "dense"]
    else:
        return ["q_proj", "v_proj", "k_proj", "o_proj"]


def format_alpaca_prompt(example: dict) -> str:
    """
    Format a single Alpaca example into the instruction-following template.
    """
    instruction = example.get("instruction", "").strip()
    input_text = example.get("input", "").strip()
    output_text = example.get("output", "").strip()

    if input_text:
        return (
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{input_text}\n\n"
            f"### Response:\n{output_text}"
        )
    else:
        return (
            f"### Instruction:\n{instruction}\n\n"
            f"### Response:\n{output_text}"
        )


def load_base_model(model_config: dict):
    """
    Load the base model with appropriate quantization settings.

    [HP-JUSTIFICATION] 4-bit NF4 quantization:
    NormalFloat4 (NF4) is information-theoretically optimal for normally
    distributed weights. Combined with double quantization, this reduces
    a 1B model from ~4GB to ~0.7GB for the frozen weights.
    """
    model_id = model_config["model_id"]

    if model_config["use_4bit"]:
        print(f"Loading {model_id} with 4-bit NF4 quantization (QLoRA)...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)
    else:
        print(f"Loading {model_id} in fp16...")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )

    model.gradient_checkpointing_enable()
    return model


def load_tokenizer(model_config: dict):
    """Load and configure the tokenizer with proper padding setup."""
    tokenizer = AutoTokenizer.from_pretrained(
        model_config["model_id"],
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"
    return tokenizer


def train_sft(
    model_name: str,
    num_epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    max_steps: int = -1,
    eval_split_ratio: float = 0.05,
):
    """Main SFT training function."""

    if model_name not in MODEL_REGISTRY:
        print(f"Error: Unknown model '{model_name}'.")
        print(f"Available models: {list(MODEL_REGISTRY.keys())}")
        sys.exit(1)

    model_config = MODEL_REGISTRY[model_name]
    print(f"\n{'='*70}")
    print(f" SFT Training: {model_config['description']}")
    print(f"{'='*70}\n")

    # -------------------------------------------------------------------------
    # Set up paths
    # -------------------------------------------------------------------------
    project_root = Path(__file__).parent.parent
    output_dir = project_root / "models" / f"{model_name}-sft"
    log_dir = project_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Load dataset and format
    # -------------------------------------------------------------------------
    print("Loading Stanford Alpaca dataset...")
    dataset = load_dataset("tatsu-lab/alpaca", split="train")
    print(f"  Total examples: {len(dataset):,}")

    print("Formatting prompts...")
    dataset = dataset.map(
        lambda x: {"text": format_alpaca_prompt(x)},
        remove_columns=dataset.column_names,
        desc="Formatting Alpaca prompts",
    )

    split = dataset.train_test_split(test_size=eval_split_ratio, seed=42)
    train_dataset = split["train"]
    eval_dataset = split["test"]
    print(f"  Train: {len(train_dataset):,} | Eval: {len(eval_dataset):,}")

    # -------------------------------------------------------------------------
    # Load model and tokenizer
    # -------------------------------------------------------------------------
    model = load_base_model(model_config)
    tokenizer = load_tokenizer(model_config)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")

    # -------------------------------------------------------------------------
    # Apply LoRA
    # -------------------------------------------------------------------------
    target_modules = get_lora_target_modules(model_name)
    lora_config = LoraConfig(
        **LORA_CONFIG,
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_config)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    print(f"  Trainable parameters: {trainable_params:,} ({100 * trainable_params / all_params:.2f}%)")

    # -------------------------------------------------------------------------
    # Configure training with SFTConfig (the correct TRL 0.12 API)
    #
    # SFTConfig extends TrainingArguments and adds:
    #   - dataset_text_field: tells TRL which column has the raw text
    #   - max_seq_length: TRL handles tokenization + truncation + padding
    #   - packing: whether to pack multiple short examples into one sequence
    #
    # By using SFTConfig + dataset_text_field, TRL handles ALL tokenization,
    # padding, and collation internally. We never touch the tokenizer for
    # data processing — we only pass raw text strings and TRL does the rest.
    # -------------------------------------------------------------------------
    sft_config = SFTConfig(
        output_dir=str(output_dir),

        # --- SFT-specific (handled by TRL, not base TrainingArguments) ---
        dataset_text_field="text",                # Column name with formatted prompts
        max_seq_length=model_config["max_seq_length"],  # TRL truncates + pads to this
        packing=False,                            # Don't pack examples (cleaner for SFT)

        # --- Training schedule ---
        num_train_epochs=num_epochs,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,            # Effective batch = 4 * 4 = 16
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=50,
        weight_decay=0.01,

        # --- Precision & Memory ---
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",

        # --- Logging ---
        logging_steps=25,
        report_to="tensorboard",

        # --- Evaluation & Checkpointing ---
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,                           # Matches eval_steps (required)
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # --- Misc ---
        dataloader_num_workers=0,                 # Avoids Windows multiprocessing issues
        seed=42,
    )

    # -------------------------------------------------------------------------
    # Create trainer and run
    # -------------------------------------------------------------------------
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )

    print(f"\nStarting SFT training...")
    start_time = time.time()
    train_result = trainer.train()
    elapsed = time.time() - start_time

    print(f"\nTraining completed in {elapsed / 60:.1f} minutes")
    print(f"  Final train loss: {train_result.training_loss:.4f}")

    # -------------------------------------------------------------------------
    # Save model + training log
    # -------------------------------------------------------------------------
    print(f"Saving model to {output_dir}...")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    log_data = {
        "model_name": model_name,
        "model_id": model_config["model_id"],
        "total_params": all_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(100 * trainable_params / all_params, 2),
        "training_time_minutes": round(elapsed / 60, 1),
        "final_train_loss": round(train_result.training_loss, 4),
        "hyperparameters": {
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "effective_batch_size": batch_size * 4,
            "learning_rate": learning_rate,
            "lora_rank": LORA_CONFIG["r"],
            "lora_alpha": LORA_CONFIG["lora_alpha"],
            "max_seq_length": model_config["max_seq_length"],
            "optimizer": "paged_adamw_8bit",
            "scheduler": "cosine",
            "warmup_steps": 50,
            "weight_decay": 0.01,
            "fp16": True,
            "gradient_checkpointing": True,
        },
        "training_log": trainer.state.log_history,
    }

    log_path = log_dir / f"{model_name}-sft-log.json"
    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=2)
    print(f"Training log saved to {log_path}")

    print(f"\n{'='*70}")
    print(f" SFT training complete: {model_name}")
    print(f" Model saved to: {output_dir}")
    print(f"{'='*70}\n")

    return str(output_dir)


# CLI Entry Point

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phase 1: Supervised Fine-Tuning (SFT) with LoRA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python 01_sft_finetune.py --model gpt2              # Fast baseline (~30 min)
  python 01_sft_finetune.py --model pythia-1b          # Stronger baseline (~90 min)
  python 01_sft_finetune.py --model gpt2 --max_steps 100  # Quick test run
        """,
    )
    parser.add_argument(
        "--model", type=str, required=True,
        choices=list(MODEL_REGISTRY.keys()),
        help="Base model to fine-tune",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_steps", type=int, default=-1)

    args = parser.parse_args()

    train_sft(
        model_name=args.model,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_steps=args.max_steps,
    )
