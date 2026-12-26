#!/usr/bin/env python3
"""
Phase 2: Train a Reward Model on Preference Data

Uses HuggingFace TRL's RewardTrainer which handles the Bradley-Terry
preference loss internally. The model learns to score (prompt, response)
pairs so that preferred responses get higher scores.

We use LoRA adapters (same as SFT) to keep VRAM usage low, and bf16
mixed precision for speed without the nan issues that fp16 can cause
with reward scores.

Usage:
    python 02_train_reward_model.py --dataset hh-rlhf
    python 02_train_reward_model.py --dataset helpsteer2
    python 02_train_reward_model.py --dataset hh-rlhf --max_samples 5000
"""

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from trl import RewardTrainer, RewardConfig


def load_preference_data(data_path, tokenizer, max_length=512, max_samples=None):
    """
    Load our preprocessed JSON and convert to the format RewardTrainer expects.

    RewardTrainer needs a dataset with columns:
      - input_ids_chosen, attention_mask_chosen
      - input_ids_rejected, attention_mask_rejected

    It handles the Bradley-Terry loss (chosen score > rejected score) internally.
    """
    with open(data_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if max_samples and max_samples < len(raw_data):
        raw_data = raw_data[:max_samples]

    chosen_texts = []
    rejected_texts = []
    for ex in raw_data:
        chosen_texts.append(f"Prompt: {ex['prompt']}\nResponse: {ex['chosen']}")
        rejected_texts.append(f"Prompt: {ex['prompt']}\nResponse: {ex['rejected']}")

    # Tokenize chosen and rejected separately
    chosen_tokens = tokenizer(
        chosen_texts, truncation=True, max_length=max_length, padding="max_length",
    )
    rejected_tokens = tokenizer(
        rejected_texts, truncation=True, max_length=max_length, padding="max_length",
    )

    # Build a HuggingFace Dataset with the column names RewardTrainer expects
    dataset_dict = {
        "input_ids_chosen": chosen_tokens["input_ids"],
        "attention_mask_chosen": chosen_tokens["attention_mask"],
        "input_ids_rejected": rejected_tokens["input_ids"],
        "attention_mask_rejected": rejected_tokens["attention_mask"],
    }

    return Dataset.from_dict(dataset_dict)


def train_reward_model(
    dataset_name,
    max_samples=None,
    epochs=2,
    batch_size=8,
    learning_rate=5e-5,
    max_length=512,
):
    """
    Train a reward model using TRL's RewardTrainer with LoRA.

    Key improvements over the manual approach:
    - LoRA: only trains ~1.6M params instead of all 124M (80x less work per step)
    - bf16: avoids the nan issues of fp16 while still being 2x faster than float32
    - RewardTrainer: handles Bradley-Terry loss, gradient accumulation, eval, and
      checkpointing automatically — fewer bugs, better edge case handling
    - Larger batch size (8): LoRA uses much less VRAM so we can afford this
    - Higher learning rate (5e-5): LoRA adapters learn faster than full fine-tuning

    Expected: ~5-10 min per epoch instead of ~25 min, and accuracy well above 51%.
    """

    project_root = Path(__file__).parent.parent

    dataset_paths = {
        "hh-rlhf": {
            "train": project_root / "data" / "hh_rlhf_train.json",
            "val": project_root / "data" / "hh_rlhf_val.json",
        },
        "helpsteer2": {
            "train": project_root / "data" / "helpsteer2_train.json",
            "val": project_root / "data" / "helpsteer2_val.json",
        },
    }

    if dataset_name not in dataset_paths:
        print(f"Unknown dataset: {dataset_name}")
        print(f"Choose from: {list(dataset_paths.keys())}")
        return

    paths = dataset_paths[dataset_name]
    if not paths["train"].exists():
        print(f"Data file not found: {paths['train']}")
        print(f"Run the preprocessing script first:")
        print(f"  python 02_preprocess_{dataset_name.replace('-', '_')}.py")
        return

    print(f"\n--- Training Reward Model on {dataset_name} ---\n")

    output_dir = project_root / "models" / f"reward-model-{dataset_name}"
    log_dir = project_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # -- Load tokenizer --
    print("Loading GPT-2 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # -- Load model --
    # num_labels=1 adds a single scalar output head on top of GPT-2
    print("Loading GPT-2 with reward head...")
    model = AutoModelForSequenceClassification.from_pretrained(
        "gpt2",
        num_labels=1,
        torch_dtype=torch.bfloat16,
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    # -- Apply LoRA --
    # Same rank/alpha as SFT for consistency across the pipeline
    # Only training ~1.6M params instead of all 124M
    print("Applying LoRA adapters...")
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.SEQ_CLS,
        target_modules=["c_attn", "c_proj"],
    )
    model = get_peft_model(model, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable parameters: {trainable:,} ({100 * trainable / total:.2f}%)")

    # -- Load and tokenize preference data --
    print("Loading and tokenizing preference data...")
    train_dataset = load_preference_data(
        str(paths["train"]), tokenizer, max_length, max_samples,
    )
    val_dataset = load_preference_data(
        str(paths["val"]), tokenizer, max_length,
        max_samples=max(100, (max_samples or 10000) // 10),
    )
    print(f"  Train pairs: {len(train_dataset):,}")
    print(f"  Val pairs:   {len(val_dataset):,}")

    # -- Configure training with RewardConfig --
    # RewardConfig extends TrainingArguments with reward-model-specific settings
    # like max_length for the preference pairs
    reward_config = RewardConfig(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=2,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=50,
        weight_decay=0.01,
        bf16=True,
        fp16=False,
        logging_steps=50,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        dataloader_num_workers=0,
        optim="adamw_torch",
        max_length=max_length,
        seed=42,
        report_to="tensorboard",
    )

    # -- Create trainer and run --
    trainer = RewardTrainer(
        model=model,
        args=reward_config,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
    )

    print(f"\nStarting training...")
    start_time = time.time()
    train_result = trainer.train()
    elapsed = time.time() - start_time

    print(f"\nTraining completed in {elapsed / 60:.1f} minutes")
    print(f"  Final train loss: {train_result.training_loss:.4f}")

    # -- Save model --
    print(f"Saving model to {output_dir}...")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # -- Evaluate final accuracy on validation set --
    print("Running final evaluation...")
    eval_results = trainer.evaluate()
    val_loss = eval_results.get("eval_loss", 0)
    # RewardTrainer reports accuracy as eval_accuracy if available
    val_acc = eval_results.get("eval_accuracy", None)

    print(f"  Val loss: {val_loss:.4f}")
    if val_acc is not None:
        print(f"  Val accuracy: {val_acc:.2%}")

    # -- Save training log --
    log_path = log_dir / f"reward-model-{dataset_name}-log.json"
    log_data = {
        "dataset": dataset_name,
        "backbone": "gpt2",
        "method": "LoRA + RewardTrainer + bf16",
        "training_time_minutes": round(elapsed / 60, 1),
        "final_train_loss": round(train_result.training_loss, 4),
        "final_val_loss": round(val_loss, 4),
        "final_val_accuracy": round(val_acc, 4) if val_acc is not None else None,
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "effective_batch_size": batch_size * 2,
            "learning_rate": learning_rate,
            "max_length": max_length,
            "lora_rank": 16,
            "lora_alpha": 32,
            "optimizer": "adamw_torch",
            "scheduler": "cosine",
            "precision": "bf16",
        },
        "training_log": trainer.state.log_history,
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=2)
    print(f"Training log saved to: {log_path}")

    print(f"\nReward model training complete for {dataset_name}!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train reward model on preference data")
    parser.add_argument(
        "--dataset", type=str, required=True,
        choices=["hh-rlhf", "helpsteer2"],
        help="Which preference dataset to train on",
    )
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit training data size")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    args = parser.parse_args()

    train_reward_model(
        dataset_name=args.dataset,
        max_samples=args.max_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )
