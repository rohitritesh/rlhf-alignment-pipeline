#!/usr/bin/env python3
"""
Phase 1: Baseline Evaluation
RLHF Pipeline

PURPOSE:
    Evaluate the SFT-trained models to establish a baseline before RLHF.
    Produces:
    1. Qualitative samples: 20 diverse prompts with generated responses
    2. Automated metrics: perplexity on a held-out evaluation set
    3. Response quality analysis: length statistics, diversity metrics
    4. Side-by-side comparison of GPT-2 vs Pythia-1B SFT outputs

METRICS EXPLANATION:
    - Perplexity: Measures how "surprised" the model is by held-out text.
      Lower is better. Typical ranges: 20-50 for well-tuned small models.
    - Distinct-1/2: Ratio of unique unigrams/bigrams to total tokens.
      Measures output diversity. Higher = more varied vocabulary.
    - Average response length: RLHF-trained models tend to produce
      longer, more detailed responses (a known effect).

USAGE:
    python 01_baseline_eval.py --model_path models/gpt2-sft
    python 01_baseline_eval.py --model_path models/gpt2-sft --compare models/pythia-1b-sft
    python 01_baseline_eval.py --model_path models/gpt2-sft --num_samples 5

REFERENCES:
    [1] Li et al. (2016). "A Diversity-Promoting Objective Function for
        Neural Conversation Models." NAACL. Introduces Distinct-n metrics.
    [2] Holtzman et al. (2020). "The Curious Case of Neural Text Degeneration."
        ICLR. Introduces nucleus sampling (top-p).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from tqdm import tqdm

# Evaluation Prompts: 20 diverse prompts covering different task types

EVAL_PROMPTS = [
    # Factual / Knowledge
    "Explain what photosynthesis is in simple terms.",
    "What are the main differences between Python and JavaScript?",
    "Describe the water cycle in three sentences.",
    # Reasoning / Analysis
    "What are the pros and cons of working from home?",
    "Why is it important to learn about history?",
    "Compare and contrast renewable and non-renewable energy sources.",
    # Creative Writing
    "Write a short poem about the ocean.",
    "Write a brief story about a robot who learns to paint.",
    "Describe a sunset over a mountain range in vivid detail.",
    # Instruction Following
    "List five tips for staying productive while studying.",
    "Give me a step-by-step guide to making a simple omelette.",
    "Explain how to set up a basic Python virtual environment.",
    # Advice / Helpfulness
    "I'm feeling stressed about exams. What should I do?",
    "What are some good habits for maintaining mental health?",
    "How can I improve my public speaking skills?",
    # Summarisation / Compression
    "Summarise the concept of machine learning in two sentences.",
    "In one paragraph, explain why exercise is important.",
    # Technical / Coding
    "Write a Python function that checks if a number is prime.",
    "Explain what a neural network is to someone with no technical background.",
    "What is the difference between supervised and unsupervised learning?",
]


def format_prompt(instruction):
    """Format an instruction using the same template used during SFT training."""
    return f"### Instruction:\n{instruction}\n\n### Response:\n"


def load_sft_model(model_path):
    """Load an SFT-trained model (base + LoRA adapter)."""
    model_path = Path(model_path)

    adapter_config_path = model_path / "adapter_config.json"
    if not adapter_config_path.exists():
        print(f"Error: No adapter_config.json found in {model_path}")
        print("Make sure you've run 01_sft_finetune.py first.")
        sys.exit(1)

    with open(adapter_config_path) as f:
        adapter_config = json.load(f)

    base_model_id = adapter_config.get("base_model_name_or_path", "")
    print(f"  Base model: {base_model_id}")

    use_4bit = "pythia" in base_model_id.lower() or "1b" in base_model_id.lower()

    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )

    model = PeftModel.from_pretrained(base_model, str(model_path))
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


@torch.no_grad()
def generate_response(model, tokenizer, prompt, max_new_tokens=256,
                      temperature=0.7, top_p=0.9):
    """
    Generate a response from the model.

    [HP-JUSTIFICATION] Generation parameters:
    - temperature=0.7: Standard evaluation temperature (Ouyang et al., 2022).
    - top_p=0.9: Nucleus sampling (Holtzman et al., 2020).
    - max_new_tokens=256: Sufficient for most instruction responses.
    """
    formatted = format_prompt(prompt)
    inputs = tokenizer(formatted, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated, skip_special_tokens=True).strip()

    # Stop at the next instruction marker if the model generates one
    for stop_seq in ["### Instruction:", "### Response:", "\n\n\n"]:
        if stop_seq in response:
            response = response[:response.index(stop_seq)].strip()

    return response


def compute_perplexity(model, tokenizer, texts, max_length=512):
    """
    Compute perplexity on a set of texts.
    Perplexity = exp(average cross-entropy loss). Lower = better.
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for text in tqdm(texts, desc="Computing perplexity"):
        inputs = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=max_length,
        ).to(model.device)

        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
            num_tokens = inputs["input_ids"].shape[1]
            total_loss += outputs.loss.item() * num_tokens
            total_tokens += num_tokens

    avg_loss = total_loss / total_tokens
    return math.exp(avg_loss)


def compute_distinct_n(texts, n=1):
    """
    Compute Distinct-n metric (Li et al., 2016).
    Distinct-n = unique n-grams / total n-grams. Higher = more diverse.
    """
    all_ngrams = []
    for text in texts:
        tokens = text.lower().split()
        ngrams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
        all_ngrams.extend(ngrams)

    if not all_ngrams:
        return 0.0
    return len(set(all_ngrams)) / len(all_ngrams)


def evaluate_model(model_path, num_samples=20, perplexity_samples=200):
    """Full evaluation of an SFT model."""
    print(f"\nEvaluating model: {model_path}")
    print("-" * 60)

    model, tokenizer = load_sft_model(model_path)

    # 1. Generate qualitative samples
    print(f"\n1. Generating {num_samples} sample responses...")
    prompts = EVAL_PROMPTS[:num_samples]
    samples = []
    for prompt in tqdm(prompts, desc="Generating"):
        response = generate_response(model, tokenizer, prompt)
        samples.append({"prompt": prompt, "response": response})

    # 2. Compute perplexity on held-out Alpaca data
    print(f"\n2. Computing perplexity on {perplexity_samples} held-out examples...")
    eval_dataset = load_dataset("tatsu-lab/alpaca", split="train")
    eval_dataset = eval_dataset.shuffle(seed=42).select(range(perplexity_samples))

    eval_texts = []
    for ex in eval_dataset:
        instruction = ex.get("instruction", "").strip()
        inp = ex.get("input", "").strip()
        output = ex.get("output", "").strip()
        if inp:
            text = f"### Instruction:\n{instruction}\n\n### Input:\n{inp}\n\n### Response:\n{output}"
        else:
            text = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
        eval_texts.append(text)

    perplexity = compute_perplexity(model, tokenizer, eval_texts)
    print(f"  Perplexity: {perplexity:.2f}")

    # 3. Compute diversity metrics
    print("\n3. Computing diversity metrics...")
    responses = [s["response"] for s in samples]
    distinct_1 = compute_distinct_n(responses, n=1)
    distinct_2 = compute_distinct_n(responses, n=2)
    print(f"  Distinct-1: {distinct_1:.4f}")
    print(f"  Distinct-2: {distinct_2:.4f}")

    # 4. Response length statistics
    lengths = [len(r.split()) for r in responses]
    avg_length = sum(lengths) / len(lengths) if lengths else 0
    print(f"\n4. Response length statistics:")
    print(f"  Average: {avg_length:.1f} words")
    print(f"  Min: {min(lengths)} | Max: {max(lengths)}")

    model_name = Path(model_path).name
    results = {
        "model_name": model_name,
        "model_path": str(model_path),
        "num_samples": num_samples,
        "metrics": {
            "perplexity": round(perplexity, 2),
            "distinct_1": round(distinct_1, 4),
            "distinct_2": round(distinct_2, 4),
            "avg_response_length_words": round(avg_length, 1),
            "min_response_length": min(lengths),
            "max_response_length": max(lengths),
        },
        "samples": samples,
    }
    return results


def save_results(results, output_dir):
    """Save evaluation results to JSON and human-readable text files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_name = results["model_name"]

    # Save full results as JSON
    json_path = output_dir / f"{model_name}-baseline-eval.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {json_path}")

    # Save samples as human-readable text
    txt_path = output_dir / f"{model_name}-samples.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write(f" Baseline Samples: {model_name}\n")
        f.write("=" * 70 + "\n\n")
        f.write("Metrics:\n")
        for k, v in results["metrics"].items():
            f.write(f"  {k}: {v}\n")
        f.write("\n" + "=" * 70 + "\n\n")

        for i, sample in enumerate(results["samples"], 1):
            f.write(f"--- Sample {i} ---\n")
            f.write(f"PROMPT: {sample['prompt']}\n\n")
            f.write(f"RESPONSE:\n{sample['response']}\n\n")
            f.write("-" * 40 + "\n\n")

    print(f"Samples saved to {txt_path}")


def save_comparison(results_a, results_b, output_dir):
    """Save a side-by-side comparison of two models."""
    output_dir = Path(output_dir)

    name_a = results_a["model_name"]
    name_b = results_b["model_name"]

    comparison = {
        "comparison": f"{name_a} vs {name_b}",
        "metrics_comparison": {
            "model_a": {"name": name_a, **results_a["metrics"]},
            "model_b": {"name": name_b, **results_b["metrics"]},
        },
        "sample_comparisons": [],
    }

    for sa, sb in zip(results_a["samples"], results_b["samples"]):
        comparison["sample_comparisons"].append({
            "prompt": sa["prompt"],
            name_a + "_response": sa["response"],
            name_b + "_response": sb["response"],
        })

    comp_path = output_dir / "baseline-comparison.json"
    with open(comp_path, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"\nComparison saved to {comp_path}")

    # Human-readable comparison
    txt_path = output_dir / "baseline-comparison.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write(" Baseline Comparison\n")
        f.write(f" {name_a} vs {name_b}\n")
        f.write("=" * 70 + "\n\n")

        f.write("METRICS:\n")
        header = f"{'Metric':<30} {name_a:<20} {name_b:<20}\n"
        f.write(header)
        f.write("-" * 70 + "\n")
        for key in results_a["metrics"]:
            val_a = results_a["metrics"][key]
            val_b = results_b["metrics"][key]
            f.write(f"{key:<30} {str(val_a):<20} {str(val_b):<20}\n")

        f.write("\n" + "=" * 70 + "\n")
        f.write(" SAMPLE COMPARISONS\n")
        f.write("=" * 70 + "\n\n")

        for i, comp_item in enumerate(comparison["sample_comparisons"], 1):
            f.write(f"\n--- Prompt {i} ---\n")
            f.write(f"PROMPT: {comp_item['prompt']}\n\n")

            key_a = name_a + "_response"
            key_b = name_b + "_response"

            f.write(f"[{name_a}]:\n")
            f.write(comp_item[key_a] + "\n\n")
            f.write(f"[{name_b}]:\n")
            f.write(comp_item[key_b] + "\n\n")
            f.write("-" * 40 + "\n")

    print(f"Comparison text saved to {txt_path}")


# CLI Entry Point

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phase 1: Baseline Evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python 01_baseline_eval.py --model_path models/gpt2-sft
  python 01_baseline_eval.py --model_path models/gpt2-sft --compare models/pythia-1b-sft
  python 01_baseline_eval.py --model_path models/gpt2-sft --num_samples 5
        """,
    )
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to the SFT-trained model directory")
    parser.add_argument("--compare", type=str, default=None,
                        help="Path to a second model for comparison")
    parser.add_argument("--num_samples", type=int, default=20,
                        help="Number of sample prompts (default: 20)")
    parser.add_argument("--perplexity_samples", type=int, default=200,
                        help="Held-out examples for perplexity (default: 200)")

    args = parser.parse_args()
    project_root = Path(__file__).parent.parent
    output_dir = project_root / "outputs"

    results_a = evaluate_model(
        args.model_path,
        num_samples=args.num_samples,
        perplexity_samples=args.perplexity_samples,
    )
    save_results(results_a, str(output_dir))

    if args.compare:
        results_b = evaluate_model(
            args.compare,
            num_samples=args.num_samples,
            perplexity_samples=args.perplexity_samples,
        )
        save_results(results_b, str(output_dir))
        save_comparison(results_a, results_b, str(output_dir))

    print("\n" + "=" * 70)
    print(" Phase 1 Evaluation Complete!")
    print("=" * 70)
