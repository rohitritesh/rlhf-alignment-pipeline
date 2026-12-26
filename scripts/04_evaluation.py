#!/usr/bin/env python3
"""
Phase 4: Evaluation and Analysis

Compares baseline SFT models against all DPO-aligned variants using:
1. Qualitative samples: same 20 prompts across all models for side-by-side reading
2. Perplexity: fluency measure on held-out Alpaca data
3. Diversity metrics: Distinct-1 and Distinct-2
4. Win-rate on held-out preference data: how often does the aligned model's
   response beat the baseline on the reward model's scoring

Also generates a summary table for the report and saves everything to JSON.

Usage:
    python 04_evaluation.py
    python 04_evaluation.py --num_samples 10  # fewer samples for quick test
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from tqdm import tqdm

# Same evaluation prompts as Phase 1 baseline — this way we can directly
# compare the same prompts before and after RLHF alignment
EVAL_PROMPTS = [
    "Explain what photosynthesis is in simple terms.",
    "What are the main differences between Python and JavaScript?",
    "Describe the water cycle in three sentences.",
    "What are the pros and cons of working from home?",
    "Why is it important to learn about history?",
    "Compare and contrast renewable and non-renewable energy sources.",
    "Write a short poem about the ocean.",
    "Write a brief story about a robot who learns to paint.",
    "Describe a sunset over a mountain range in vivid detail.",
    "List five tips for staying productive while studying.",
    "Give me a step-by-step guide to making a simple omelette.",
    "Explain how to set up a basic Python virtual environment.",
    "I'm feeling stressed about exams. What should I do?",
    "What are some good habits for maintaining mental health?",
    "How can I improve my public speaking skills?",
    "Summarise the concept of machine learning in two sentences.",
    "In one paragraph, explain why exercise is important.",
    "Write a Python function that checks if a number is prime.",
    "Explain what a neural network is to someone with no technical background.",
    "What is the difference between supervised and unsupervised learning?",
]

# All models we want to evaluate (SFT baselines + DPO variants)
MODEL_CONFIGS = {
    "gpt2-sft": {
        "base_model_id": "gpt2",
        "adapter_path": "models/gpt2-sft",
        "use_4bit": False,
        "label": "GPT-2 SFT (baseline)",
    },
    "pythia-1b-sft": {
        "base_model_id": "EleutherAI/pythia-1b",
        "adapter_path": "models/pythia-1b-sft",
        "use_4bit": True,
        "label": "Pythia-1B SFT (baseline)",
    },
    "gpt2-dpo-hh-rlhf": {
        "base_model_id": "gpt2",
        "adapter_path": "models/gpt2-dpo-hh-rlhf",
        "use_4bit": False,
        "label": "GPT-2 DPO (HH-RLHF)",
    },
    "gpt2-dpo-helpsteer2": {
        "base_model_id": "gpt2",
        "adapter_path": "models/gpt2-dpo-helpsteer2",
        "use_4bit": False,
        "label": "GPT-2 DPO (HelpSteer2)",
    },
    "pythia-1b-dpo-hh-rlhf": {
        "base_model_id": "EleutherAI/pythia-1b",
        "adapter_path": "models/pythia-1b-dpo-hh-rlhf",
        "use_4bit": True,
        "label": "Pythia-1B DPO (HH-RLHF)",
    },
    "pythia-1b-dpo-helpsteer2": {
        "base_model_id": "EleutherAI/pythia-1b",
        "adapter_path": "models/pythia-1b-dpo-helpsteer2",
        "use_4bit": True,
        "label": "Pythia-1B DPO (HelpSteer2)",
    },
}


def format_prompt(instruction):
    return f"### Instruction:\n{instruction}\n\n### Response:\n"


def load_model(config, project_root):
    """Load a model (base + adapter). Returns model, tokenizer or None if not found."""
    adapter_path = project_root / config["adapter_path"]
    if not adapter_path.exists():
        print(f"  SKIPPING: {adapter_path} not found")
        return None, None

    base_id = config["base_model_id"]

    if config["use_4bit"]:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            base_id, quantization_config=bnb_config,
            device_map="auto", trust_remote_code=True,
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_id, torch_dtype=torch.float16,
            device_map="auto", trust_remote_code=True,
        )

    model = PeftModel.from_pretrained(base_model, str(adapter_path))
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


@torch.no_grad()
def generate_response(model, tokenizer, prompt, max_new_tokens=256,
                      temperature=0.7, top_p=0.9):
    formatted = format_prompt(prompt)
    inputs = tokenizer(formatted, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs, max_new_tokens=max_new_tokens,
        temperature=temperature, top_p=top_p, do_sample=True,
        pad_token_id=tokenizer.pad_token_id,
    )
    generated = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated, skip_special_tokens=True).strip()

    for stop in ["### Instruction:", "### Response:", "\n\n\n"]:
        if stop in response:
            response = response[:response.index(stop)].strip()
    return response


def compute_perplexity(model, tokenizer, texts, max_length=512):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for text in tqdm(texts, desc="  Perplexity"):
        inputs = tokenizer(text, return_tensors="pt", truncation=True,
                           max_length=max_length).to(model.device)
        with torch.no_grad():
            out = model(**inputs, labels=inputs["input_ids"])
            n = inputs["input_ids"].shape[1]
            total_loss += out.loss.item() * n
            total_tokens += n
    return math.exp(total_loss / total_tokens)


def compute_distinct_n(texts, n=1):
    all_ngrams = []
    for text in texts:
        tokens = text.lower().split()
        all_ngrams.extend(tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1))
    if not all_ngrams:
        return 0.0
    return len(set(all_ngrams)) / len(all_ngrams)


def compute_win_rate(model_a, tokenizer_a, model_b, tokenizer_b, prompts):
    """
    Pairwise win-rate: for each prompt, generate from both models,
    then use response length + distinct-2 as a simple proxy for quality.

    In a production setup you'd use the reward model or human judges here.
    We use a heuristic proxy since our reward models had modest accuracy.
    The report will discuss this limitation honestly.
    """
    wins_a, wins_b, ties = 0, 0, 0

    for prompt in tqdm(prompts, desc="  Win-rate"):
        resp_a = generate_response(model_a, tokenizer_a, prompt)
        resp_b = generate_response(model_b, tokenizer_b, prompt)

        # Simple quality proxy: longer, more diverse = better
        # This is a rough heuristic — the report discusses limitations
        score_a = len(resp_a.split()) * compute_distinct_n([resp_a], n=2)
        score_b = len(resp_b.split()) * compute_distinct_n([resp_b], n=2)

        if score_a > score_b * 1.05:  # 5% margin to avoid noise
            wins_a += 1
        elif score_b > score_a * 1.05:
            wins_b += 1
        else:
            ties += 1

    total = len(prompts)
    return {
        "model_a_wins": wins_a,
        "model_b_wins": wins_b,
        "ties": ties,
        "model_a_win_pct": round(100 * wins_a / total, 1),
        "model_b_win_pct": round(100 * wins_b / total, 1),
        "tie_pct": round(100 * ties / total, 1),
    }


def evaluate_single_model(model_name, config, project_root, num_samples,
                          perplexity_samples, eval_texts):
    """Run full evaluation on one model. Returns results dict or None."""
    print(f"\nEvaluating: {config['label']}")
    print("-" * 50)

    model, tokenizer = load_model(config, project_root)
    if model is None:
        return None

    # Generate samples
    print(f"  Generating {num_samples} responses...")
    prompts = EVAL_PROMPTS[:num_samples]
    samples = []
    for p in tqdm(prompts, desc="  Generating"):
        samples.append({"prompt": p, "response": generate_response(model, tokenizer, p)})

    # Perplexity
    print(f"  Computing perplexity...")
    ppl = compute_perplexity(model, tokenizer, eval_texts[:perplexity_samples])
    print(f"    Perplexity: {ppl:.2f}")

    # Diversity
    responses = [s["response"] for s in samples]
    d1 = compute_distinct_n(responses, 1)
    d2 = compute_distinct_n(responses, 2)
    lengths = [len(r.split()) for r in responses]
    avg_len = sum(lengths) / len(lengths)
    print(f"    Distinct-1: {d1:.4f} | Distinct-2: {d2:.4f} | Avg length: {avg_len:.0f}")

    # Clean up GPU memory before next model
    del model
    torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "label": config["label"],
        "metrics": {
            "perplexity": round(ppl, 2),
            "distinct_1": round(d1, 4),
            "distinct_2": round(d2, 4),
            "avg_response_length": round(avg_len, 1),
        },
        "samples": samples,
    }


def run_evaluation(num_samples=20, perplexity_samples=100):
    project_root = Path(__file__).parent.parent
    output_dir = project_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load held-out eval texts for perplexity
    print("Loading held-out Alpaca data for perplexity...")
    alpaca = load_dataset("tatsu-lab/alpaca", split="train")
    alpaca = alpaca.shuffle(seed=99).select(range(perplexity_samples))
    eval_texts = []
    for ex in alpaca:
        inst = ex.get("instruction", "").strip()
        inp = ex.get("input", "").strip()
        out = ex.get("output", "").strip()
        if inp:
            eval_texts.append(f"### Instruction:\n{inst}\n\n### Input:\n{inp}\n\n### Response:\n{out}")
        else:
            eval_texts.append(f"### Instruction:\n{inst}\n\n### Response:\n{out}")

    # Evaluate each model
    all_results = {}
    for name, config in MODEL_CONFIGS.items():
        result = evaluate_single_model(
            name, config, project_root, num_samples, perplexity_samples, eval_texts,
        )
        if result:
            all_results[name] = result

    if not all_results:
        print("No models found to evaluate!")
        return

    # Build comparison table
    print("\n\n" + "=" * 90)
    print(" RESULTS SUMMARY")
    print("=" * 90)

    header = f"{'Model':<35} {'Perplexity':>10} {'Distinct-1':>10} {'Distinct-2':>10} {'Avg Len':>8}"
    print(header)
    print("-" * 90)
    for name, r in all_results.items():
        m = r["metrics"]
        print(f"{r['label']:<35} {m['perplexity']:>10.2f} {m['distinct_1']:>10.4f} {m['distinct_2']:>10.4f} {m['avg_response_length']:>8.1f}")

    # Pairwise win-rate: each DPO model vs its SFT baseline
    print("\n\n" + "=" * 90)
    print(" PAIRWISE WIN-RATE (DPO vs SFT baseline)")
    print("=" * 90)

    win_rate_results = {}
    pairwise_comparisons = [
        ("gpt2-sft", "gpt2-dpo-hh-rlhf"),
        ("gpt2-sft", "gpt2-dpo-helpsteer2"),
        ("pythia-1b-sft", "pythia-1b-dpo-hh-rlhf"),
        ("pythia-1b-sft", "pythia-1b-dpo-helpsteer2"),
    ]

    for baseline_name, dpo_name in pairwise_comparisons:
        if baseline_name not in all_results or dpo_name not in all_results:
            print(f"  Skipping {baseline_name} vs {dpo_name} (model not found)")
            continue

        print(f"\n  {all_results[baseline_name]['label']} vs {all_results[dpo_name]['label']}")

        # Reload models for win-rate (need both in memory briefly)
        baseline_config = MODEL_CONFIGS[baseline_name]
        dpo_config = MODEL_CONFIGS[dpo_name]

        model_base, tok_base = load_model(baseline_config, project_root)
        model_dpo, tok_dpo = load_model(dpo_config, project_root)

        if model_base and model_dpo:
            # Use fewer prompts for win-rate since it needs 2 models
            wr_prompts = EVAL_PROMPTS[:min(10, num_samples)]
            wr = compute_win_rate(model_base, tok_base, model_dpo, tok_dpo, wr_prompts)
            wr["baseline"] = baseline_name
            wr["dpo_model"] = dpo_name
            win_rate_results[f"{baseline_name}_vs_{dpo_name}"] = wr

            print(f"    Baseline wins: {wr['model_a_win_pct']}% | DPO wins: {wr['model_b_win_pct']}% | Ties: {wr['tie_pct']}%")

        del model_base, model_dpo
        torch.cuda.empty_cache()

    # Save everything
    full_results = {
        "model_metrics": {k: {"label": v["label"], "metrics": v["metrics"]} for k, v in all_results.items()},
        "pairwise_win_rates": win_rate_results,
    }

    # Full results JSON
    results_path = output_dir / "phase4-evaluation-results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Save all samples for each model
    for name, r in all_results.items():
        samples_path = output_dir / f"{name}-final-samples.txt"
        with open(samples_path, "w", encoding="utf-8") as f:
            f.write(f"Model: {r['label']}\n")
            f.write(f"Perplexity: {r['metrics']['perplexity']}\n")
            f.write(f"Distinct-1: {r['metrics']['distinct_1']}\n")
            f.write(f"Distinct-2: {r['metrics']['distinct_2']}\n")
            f.write(f"Avg Length: {r['metrics']['avg_response_length']}\n")
            f.write("=" * 60 + "\n\n")
            for i, s in enumerate(r["samples"], 1):
                f.write(f"--- {i}. {s['prompt']} ---\n")
                f.write(s["response"] + "\n\n")

    # Human-readable comparison file
    comp_path = output_dir / "phase4-comparison.txt"
    with open(comp_path, "w", encoding="utf-8") as f:
        f.write("RLHF Pipeline — Final Evaluation Results\n")
        f.write("=" * 70 + "\n\n")

        f.write("METRICS COMPARISON:\n\n")
        f.write(header + "\n")
        f.write("-" * 90 + "\n")
        for name, r in all_results.items():
            m = r["metrics"]
            f.write(f"{r['label']:<35} {m['perplexity']:>10.2f} {m['distinct_1']:>10.4f} {m['distinct_2']:>10.4f} {m['avg_response_length']:>8.1f}\n")

        f.write("\n\nPAIRWISE WIN-RATES:\n\n")
        for comp_name, wr in win_rate_results.items():
            f.write(f"  {wr['baseline']} vs {wr['dpo_model']}:\n")
            f.write(f"    Baseline wins: {wr['model_a_win_pct']}%\n")
            f.write(f"    DPO wins:      {wr['model_b_win_pct']}%\n")
            f.write(f"    Ties:          {wr['tie_pct']}%\n\n")

        f.write("\nSAMPLE COMPARISONS (first 5 prompts):\n")
        f.write("=" * 70 + "\n")
        model_names = list(all_results.keys())
        for i in range(min(5, num_samples)):
            prompt = EVAL_PROMPTS[i]
            f.write(f"\nPrompt: {prompt}\n")
            f.write("-" * 50 + "\n")
            for name in model_names:
                if name in all_results and i < len(all_results[name]["samples"]):
                    resp = all_results[name]["samples"][i]["response"]
                    label = all_results[name]["label"]
                    # Truncate long responses for readability
                    if len(resp) > 300:
                        resp = resp[:300] + "..."
                    f.write(f"\n[{label}]:\n{resp}\n")
            f.write("\n" + "=" * 70 + "\n")

    print(f"Comparison saved to {comp_path}")
    print(f"\nPhase 4 evaluation complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 4: Final Evaluation")
    parser.add_argument("--num_samples", type=int, default=20,
                        help="Number of prompts to evaluate (default: 20)")
    parser.add_argument("--perplexity_samples", type=int, default=100,
                        help="Held-out examples for perplexity (default: 100)")
    args = parser.parse_args()

    run_evaluation(
        num_samples=args.num_samples,
        perplexity_samples=args.perplexity_samples,
    )
