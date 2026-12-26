#!/usr/bin/env python3
"""
Phase 3: DPO (Direct Preference Optimization) Alignment

DPO skips the separate reward model entirely. Instead of training a reward
model and then using PPO to optimize against it, DPO trains the policy
directly on the preference pairs. It treats the language model itself as
an implicit reward model.

This is mathematically equivalent to PPO-based RLHF (Rafailov et al., 2023)
but much simpler and more stable to train. It only needs two models in memory
(the policy and a frozen reference copy) instead of four (policy, reference,
reward model, value head) — critical for fitting in 8GB VRAM.

We run a 2x2 experiment matrix:
  - 2 base models: GPT-2 SFT, Pythia-1B SFT
  - 2 preference datasets: HH-RLHF, HelpSteer2
  = 4 experiments total

Usage:
    # Single experiment
    python 03_dpo_training.py --model gpt2 --dataset hh-rlhf

    # All four experiments
    python 03_dpo_training.py --model gpt2 --dataset hh-rlhf
    python 03_dpo_training.py --model gpt2 --dataset helpsteer2
    python 03_dpo_training.py --model pythia-1b --dataset hh-rlhf
    python 03_dpo_training.py --model pythia-1b --dataset helpsteer2

    # Quick test
    python 03_dpo_training.py --model gpt2 --dataset hh-rlhf --max_samples 500

References:
    Rafailov et al. (2023). "Direct Preference Optimization: Your Language
    Model is Secretly a Reward Model." NeurIPS 2023.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOTrainer, DPOConfig


# Which SFT model to load for each base model name
MODEL_PATHS = {
    "gpt2": {
        "model_id": "gpt2",
        "sft_path": "models/gpt2-sft",
        "use_4bit": False,
        "description": "GPT-2 124M",
    },
    "pythia-1b": {
        "model_id": "EleutherAI/pythia-1b",
        "sft_path": "models/pythia-1b-sft",
        "use_4bit": True,
        "description": "Pythia 1B",
    },
}

DATASET_PATHS = {
    "hh-rlhf": {"train": "data/hh_rlhf_train.json", "val": "data/hh_rlhf_val.json"},
    "helpsteer2": {"train": "data/helpsteer2_train.json", "val": "data/helpsteer2_val.json"},
}


def load_sft_model_for_dpo(model_config, project_root):
    """
    Load the SFT-trained model (base + LoRA merged) for DPO training.

    For DPO we need to merge the LoRA adapters back into the base model
    first, then apply fresh LoRA adapters for the DPO training phase.
    This way DPO learns on top of what SFT already taught.
    """
    sft_path = project_root / model_config["sft_path"]
    model_id = model_config["model_id"]

    if not sft_path.exists():
        print(f"ERROR: SFT model not found at {sft_path}")
        print(f"Run Phase 1 first: python 01_sft_finetune.py --model {model_id}")
        return None, None

    print(f"Loading base model: {model_id}")

    if model_config["use_4bit"]:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=bnb_config,
            device_map="auto", trust_remote_code=True,
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16,
            device_map="auto", trust_remote_code=True,
        )

    # Load the SFT LoRA adapter and merge it into the base model
    print(f"Loading SFT adapter from {sft_path} and merging...")
    model = PeftModel.from_pretrained(base_model, str(sft_path))
    model = model.merge_and_unload()

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(sft_path))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"  # DPO needs left padding for generation

    return model, tokenizer


def load_preference_dataset(data_path, max_samples=None):
    """
    Load preference data and format it for DPOTrainer.

    DPOTrainer expects a dataset with columns: prompt, chosen, rejected
    where chosen and rejected are the full response texts (not tokenized).
    The trainer handles tokenization internally.
    """
    with open(data_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if max_samples and max_samples < len(raw_data):
        raw_data = raw_data[:max_samples]

    # DPOTrainer wants simple text columns
    prompts = [ex["prompt"] for ex in raw_data]
    chosen = [ex["chosen"] for ex in raw_data]
    rejected = [ex["rejected"] for ex in raw_data]

    return Dataset.from_dict({
        "prompt": prompts,
        "chosen": chosen,
        "rejected": rejected,
    })


def run_dpo_experiment(
    model_name,
    dataset_name,
    max_samples=None,
    num_epochs=1,
    batch_size=4,
    learning_rate=5e-5,
    max_length=256,
    beta=0.1,
):
    """
    Run a single DPO experiment.

    Key hyperparameters:
    - beta=0.1: Controls how far DPO can deviate from the reference policy.
      Lower beta = more aggressive optimization (risk of reward hacking).
      Higher beta = more conservative (stays closer to SFT behavior).
      0.1 is the default from the DPO paper and works well in practice.
    - learning_rate=5e-5: Standard for LoRA-based DPO.
    - max_length=256: Preference pairs truncated to this length. Keeps
      training fast while capturing most of the response quality signal.
    - num_epochs=1: DPO converges quickly; more epochs risk overfitting
      to the preference data.
    """

    project_root = Path(__file__).parent.parent

    if model_name not in MODEL_PATHS:
        print(f"Unknown model: {model_name}. Choose from: {list(MODEL_PATHS.keys())}")
        return
    if dataset_name not in DATASET_PATHS:
        print(f"Unknown dataset: {dataset_name}. Choose from: {list(DATASET_PATHS.keys())}")
        return

    model_config = MODEL_PATHS[model_name]
    data_paths = DATASET_PATHS[dataset_name]
    experiment_name = f"{model_name}-dpo-{dataset_name}"

    print(f"\n--- DPO Experiment: {model_config['description']} + {dataset_name} ---\n")

    output_dir = project_root / "models" / experiment_name
    log_dir = project_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Load the SFT model (this becomes the policy that DPO will optimize)
    model, tokenizer = load_sft_model_for_dpo(model_config, project_root)
    if model is None:
        return

    # Apply fresh LoRA adapters for DPO training
    # We use the same LoRA config as SFT for consistency
    print("Applying fresh LoRA adapters for DPO...")
    if model_name == "gpt2":
        target_modules = ["c_attn", "c_proj"]
    else:
        target_modules = ["query_key_value", "dense"]

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=target_modules,
    )

    # Load preference data
    train_path = project_root / data_paths["train"]
    val_path = project_root / data_paths["val"]

    if not train_path.exists():
        print(f"Data not found: {train_path}")
        print(f"Run preprocessing first: python 02_preprocess_{dataset_name.replace('-','_')}.py")
        return

    print("Loading preference data...")
    train_dataset = load_preference_dataset(str(train_path), max_samples)
    val_dataset = load_preference_dataset(str(val_path), max_samples=min(500, max_samples or 500))
    print(f"  Train: {len(train_dataset):,} | Val: {len(val_dataset):,}")

    # Configure DPO training
    dpo_config = DPOConfig(
        output_dir=str(output_dir),
        beta=beta,  # KL penalty coefficient (how conservative the optimization is)
        max_length=max_length,

        # Training schedule
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,  # effective batch = 4 * 4 = 16
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=30,
        weight_decay=0.01,

        # Precision
        bf16=True,
        fp16=False,

        # Logging and saving
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # Misc
        dataloader_num_workers=0,
        gradient_checkpointing=True,
        seed=42,
        report_to="tensorboard",
    )

    # Create DPO trainer
    trainer = DPOTrainer(
        model=model,
        args=dpo_config,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    print(f"\nStarting DPO training (beta={beta})...")
    start_time = time.time()
    train_result = trainer.train()
    elapsed = time.time() - start_time

    print(f"\nDPO training completed in {elapsed/60:.1f} minutes")
    print(f"  Final train loss: {train_result.training_loss:.4f}")

    # Save model
    print(f"Saving to {output_dir}...")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Save training log
    log_path = log_dir / f"{experiment_name}-log.json"
    log_data = {
        "experiment": experiment_name,
        "base_model": model_config["description"],
        "preference_dataset": dataset_name,
        "method": "DPO + LoRA + bf16",
        "training_time_minutes": round(elapsed / 60, 1),
        "final_train_loss": round(train_result.training_loss, 4),
        "hyperparameters": {
            "beta": beta,
            "epochs": num_epochs,
            "batch_size": batch_size,
            "effective_batch_size": batch_size * 4,
            "learning_rate": learning_rate,
            "max_length": max_length,
            "lora_rank": 16,
            "lora_alpha": 32,
            "precision": "bf16",
        },
        "training_log": trainer.state.log_history,
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=2)
    print(f"Log saved to: {log_path}")

    print(f"\nExperiment {experiment_name} complete!")
    return str(output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 3: DPO Alignment Training")
    parser.add_argument("--model", type=str, required=True,
                        choices=list(MODEL_PATHS.keys()),
                        help="Base SFT model to align")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=list(DATASET_PATHS.keys()),
                        help="Preference dataset to use")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--beta", type=float, default=0.1,
                        help="DPO beta (KL penalty strength, default 0.1)")
    args = parser.parse_args()

    run_dpo_experiment(
        model_name=args.model,
        dataset_name=args.dataset,
        max_samples=args.max_samples,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        beta=args.beta,
    )
