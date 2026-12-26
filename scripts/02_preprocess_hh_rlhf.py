#!/usr/bin/env python3
"""
Phase 2: Preprocess the Anthropic HH-RLHF dataset

Downloads the Anthropic HH-RLHF (Helpful-Harmless) preference dataset and
converts it into the standard format needed for reward model training:
    [prompt, chosen_response, rejected_response]

The HH-RLHF dataset (Bai et al., 2022) contains conversations where human
annotators picked the more helpful and less harmful response. It's one of
the most widely used preference datasets in RLHF research.

Usage:
    python 02_preprocess_hh_rlhf.py
    python 02_preprocess_hh_rlhf.py --max_samples 5000  # smaller subset
"""

import argparse
import json
from pathlib import Path
from datasets import load_dataset


def extract_prompt_and_response(conversation_text):
    """
    The HH-RLHF dataset stores conversations as a single string with
    '\n\nHuman: ...' and '\n\nAssistant: ...' turns. We need to split
    this into the prompt (everything up to the last Assistant turn)
    and the response (the last Assistant turn).

    Example input:
        "\n\nHuman: What is gravity?\n\nAssistant: Gravity is a force..."

    Returns:
        ("What is gravity?", "Gravity is a force...")
    """
    if "\n\nAssistant:" not in conversation_text:
        return None, None

    # Split on the LAST assistant turn
    parts = conversation_text.rsplit("\n\nAssistant:", 1)
    prompt_part = parts[0].strip()
    response_part = parts[1].strip() if len(parts) > 1 else ""

    # Clean up the prompt: remove leading \n\nHuman: prefix
    if prompt_part.startswith("\n\nHuman:"):
        prompt_part = prompt_part[len("\n\nHuman:"):].strip()

    # For multi-turn conversations, keep the full context as the prompt
    # This preserves the dialogue history which is important for the
    # reward model to understand context
    return prompt_part, response_part


def preprocess_hh_rlhf(max_samples=None, output_dir="data"):
    """
    Download and preprocess the HH-RLHF dataset.

    The dataset has 'chosen' and 'rejected' columns, each containing
    a full conversation string. We extract the prompt and final response
    from each, then pair them up.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading Anthropic HH-RLHF dataset...")
    dataset = load_dataset("Anthropic/hh-rlhf", split="train")
    print(f"  Raw examples: {len(dataset):,}")

    if max_samples and max_samples < len(dataset):
        dataset = dataset.shuffle(seed=42).select(range(max_samples))
        print(f"  Using subset: {max_samples:,} examples")

    # Process each example into our standard format
    processed = []
    skipped = 0

    for i, example in enumerate(dataset):
        chosen_text = example["chosen"]
        rejected_text = example["rejected"]

        # Extract prompt and response from both chosen and rejected
        chosen_prompt, chosen_response = extract_prompt_and_response(chosen_text)
        rejected_prompt, rejected_response = extract_prompt_and_response(rejected_text)

        # Both should share the same prompt (they're responses to the same query)
        # Skip if extraction failed or responses are empty
        if not chosen_response or not rejected_response:
            skipped += 1
            continue

        if not chosen_prompt:
            skipped += 1
            continue

        processed.append({
            "prompt": chosen_prompt,
            "chosen": chosen_response,
            "rejected": rejected_response,
        })

        if (i + 1) % 10000 == 0:
            print(f"  Processed {i + 1:,} examples...")

    print(f"  Valid examples: {len(processed):,}")
    print(f"  Skipped (malformed): {skipped:,}")

    # Split into train (95%) and validation (5%)
    split_idx = int(len(processed) * 0.95)
    train_data = processed[:split_idx]
    val_data = processed[split_idx:]

    # Save as JSON files
    train_path = output_dir / "hh_rlhf_train.json"
    val_path = output_dir / "hh_rlhf_val.json"

    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)
    with open(val_path, "w", encoding="utf-8") as f:
        json.dump(val_data, f, indent=2, ensure_ascii=False)

    print(f"\n  Train set: {len(train_data):,} examples -> {train_path}")
    print(f"  Val set:   {len(val_data):,} examples -> {val_path}")

    # Show a few examples so we can sanity check
    print("\n  Sample from the processed data:")
    for j in range(min(3, len(processed))):
        ex = processed[j]
        print(f"\n  --- Example {j+1} ---")
        print(f"  Prompt:   {ex['prompt'][:100]}...")
        print(f"  Chosen:   {ex['chosen'][:100]}...")
        print(f"  Rejected: {ex['rejected'][:100]}...")

    return train_path, val_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess HH-RLHF dataset")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit dataset size (default: use all)")
    parser.add_argument("--output_dir", type=str, default="data",
                        help="Where to save processed data")
    args = parser.parse_args()

    preprocess_hh_rlhf(
        max_samples=args.max_samples,
        output_dir=args.output_dir,
    )
    print("\nHH-RLHF preprocessing complete!")
