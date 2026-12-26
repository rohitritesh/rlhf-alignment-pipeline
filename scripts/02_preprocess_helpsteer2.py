#!/usr/bin/env python3
"""
Phase 2: Preprocess NVIDIA's HelpSteer2 dataset

HelpSteer2 (Wang et al., 2023) is different from HH-RLHF. Instead of
explicit chosen/rejected pairs, it rates each response on a 0-4 scale
across multiple dimensions: helpfulness, correctness, coherence,
complexity, and verbosity.

To create preference pairs, we group responses by prompt and pick the
highest-rated as "chosen" and lowest-rated as "rejected". This is a
standard approach when working with score-based preference datasets.

Usage:
    python 02_preprocess_helpsteer2.py
    python 02_preprocess_helpsteer2.py --max_samples 5000
"""

import argparse
import json
from pathlib import Path
from collections import defaultdict
from datasets import load_dataset


def compute_quality_score(example):
    """
    Combine the individual rating dimensions into a single quality score.

    HelpSteer2 rates on: helpfulness, correctness, coherence, complexity, verbosity
    All are on a 0-4 scale. We weight them based on what matters most for
    a helpful assistant:
        - helpfulness (weight 2.0): most important — is the response actually useful?
        - correctness (weight 2.0): equally important — is it factually right?
        - coherence (weight 1.0): does it make sense and flow well?
        - complexity (weight 0.5): slightly penalise unnecessarily complex responses
        - verbosity (weight -0.5): slightly penalise overly verbose responses

    These weights roughly follow the InstructGPT finding that helpfulness and
    correctness are the strongest predictors of human preference.
    """
    score = (
        2.0 * example.get("helpfulness", 0)
        + 2.0 * example.get("correctness", 0)
        + 1.0 * example.get("coherence", 0)
        + 0.5 * example.get("complexity", 0)
        - 0.5 * example.get("verbosity", 0)
    )
    return score


def preprocess_helpsteer2(max_samples=None, output_dir="data"):
    """
    Download HelpSteer2 and convert to preference pairs.

    Strategy: group all responses by their prompt, then for each prompt
    pick the highest-scoring response as "chosen" and lowest as "rejected".
    We only keep pairs where the score gap is meaningful (>= 1.0) to ensure
    clear preference signal for the reward model.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading NVIDIA HelpSteer2 dataset...")
    dataset = load_dataset("nvidia/HelpSteer2", split="train")
    print(f"  Raw examples: {len(dataset):,}")

    # Group responses by prompt
    # Each prompt may have multiple responses with different scores
    prompt_groups = defaultdict(list)

    for example in dataset:
        prompt = example["prompt"].strip()
        response = example["response"].strip()
        score = compute_quality_score(example)

        prompt_groups[prompt].append({
            "response": response,
            "score": score,
        })

    print(f"  Unique prompts: {len(prompt_groups):,}")

    # Create preference pairs from the grouped responses
    processed = []
    skipped_single = 0  # prompts with only one response
    skipped_close = 0   # prompts where best and worst are too similar

    for prompt, responses in prompt_groups.items():
        if len(responses) < 2:
            skipped_single += 1
            continue

        # Sort by score: best first
        responses.sort(key=lambda x: x["score"], reverse=True)
        best = responses[0]
        worst = responses[-1]

        # Only keep pairs with a meaningful score gap
        # This ensures the reward model gets clear training signal
        score_gap = best["score"] - worst["score"]
        if score_gap < 1.0:
            skipped_close += 1
            continue

        processed.append({
            "prompt": prompt,
            "chosen": best["response"],
            "rejected": worst["response"],
            "chosen_score": round(best["score"], 2),
            "rejected_score": round(worst["score"], 2),
        })

    print(f"  Valid preference pairs: {len(processed):,}")
    print(f"  Skipped (single response): {skipped_single:,}")
    print(f"  Skipped (scores too close): {skipped_close:,}")

    # Optionally limit the dataset size
    if max_samples and max_samples < len(processed):
        processed = processed[:max_samples]
        print(f"  Using subset: {max_samples:,} examples")

    # Split into train (95%) and validation (5%)
    split_idx = int(len(processed) * 0.95)
    train_data = processed[:split_idx]
    val_data = processed[split_idx:]

    train_path = output_dir / "helpsteer2_train.json"
    val_path = output_dir / "helpsteer2_val.json"

    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)
    with open(val_path, "w", encoding="utf-8") as f:
        json.dump(val_data, f, indent=2, ensure_ascii=False)

    print(f"\n  Train set: {len(train_data):,} examples -> {train_path}")
    print(f"  Val set:   {len(val_data):,} examples -> {val_path}")

    # Show a few examples
    print("\n  Sample from the processed data:")
    for j in range(min(3, len(processed))):
        ex = processed[j]
        print(f"\n  --- Example {j+1} ---")
        print(f"  Prompt:         {ex['prompt'][:100]}...")
        print(f"  Chosen (score {ex['chosen_score']}):  {ex['chosen'][:80]}...")
        print(f"  Rejected (score {ex['rejected_score']}): {ex['rejected'][:80]}...")

    return train_path, val_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess HelpSteer2 dataset")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit dataset size (default: use all)")
    parser.add_argument("--output_dir", type=str, default="data",
                        help="Where to save processed data")
    args = parser.parse_args()

    preprocess_helpsteer2(
        max_samples=args.max_samples,
        output_dir=args.output_dir,
    )
    print("\nHelpSteer2 preprocessing complete!")
