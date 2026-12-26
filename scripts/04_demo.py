#!/usr/bin/env python3
"""
Phase 4: Interactive Demo of the Aligned Model

Launches a Gradio web interface where you can chat with any of the trained
models (SFT baselines and DPO-aligned variants) and compare their outputs
side by side.

Usage:
    python 04_demo.py
    python 04_demo.py --port 7861  # custom port
"""

import argparse
import json
from pathlib import Path

import torch
import gradio as gr
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Available models for the demo dropdown
DEMO_MODELS = {
    "GPT-2 SFT (baseline)": {"base": "gpt2", "adapter": "models/gpt2-sft", "4bit": False},
    "GPT-2 DPO (HH-RLHF)": {"base": "gpt2", "adapter": "models/gpt2-dpo-hh-rlhf", "4bit": False},
    "GPT-2 DPO (HelpSteer2)": {"base": "gpt2", "adapter": "models/gpt2-dpo-helpsteer2", "4bit": False},
    "Pythia-1B SFT (baseline)": {"base": "EleutherAI/pythia-1b", "adapter": "models/pythia-1b-sft", "4bit": True},
    "Pythia-1B DPO (HH-RLHF)": {"base": "EleutherAI/pythia-1b", "adapter": "models/pythia-1b-dpo-hh-rlhf", "4bit": True},
    "Pythia-1B DPO (HelpSteer2)": {"base": "EleutherAI/pythia-1b", "adapter": "models/pythia-1b-dpo-helpsteer2", "4bit": True},
}

PROJECT_ROOT = Path(__file__).parent.parent
loaded_models = {}  # cache to avoid reloading


def load_demo_model(model_name):
    """Load a model for the demo, with caching."""
    if model_name in loaded_models:
        return loaded_models[model_name]

    config = DEMO_MODELS[model_name]
    adapter_path = PROJECT_ROOT / config["adapter"]

    if not adapter_path.exists():
        return None, None

    if config["4bit"]:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
        )
        base = AutoModelForCausalLM.from_pretrained(
            config["base"], quantization_config=bnb, device_map="auto", trust_remote_code=True,
        )
    else:
        base = AutoModelForCausalLM.from_pretrained(
            config["base"], torch_dtype=torch.float16, device_map="auto", trust_remote_code=True,
        )

    model = PeftModel.from_pretrained(base, str(adapter_path))
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    loaded_models[model_name] = (model, tokenizer)
    return model, tokenizer


@torch.no_grad()
def generate(model_name, prompt, max_tokens, temperature):
    """Generate a response from the selected model."""
    if not prompt.strip():
        return "Please enter a prompt."

    model, tokenizer = load_demo_model(model_name)
    if model is None:
        return f"Model not found. Make sure you've trained it first."

    formatted = f"### Instruction:\n{prompt.strip()}\n\n### Response:\n"
    inputs = tokenizer(formatted, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=int(max_tokens),
        temperature=float(temperature),
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id,
    )

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated, skip_special_tokens=True).strip()

    for stop in ["### Instruction:", "### Response:", "\n\n\n"]:
        if stop in response:
            response = response[:response.index(stop)].strip()

    return response


def compare_models(prompt, model_a_name, model_b_name, max_tokens, temperature):
    """Generate from two models and show side by side."""
    resp_a = generate(model_a_name, prompt, max_tokens, temperature)
    resp_b = generate(model_b_name, prompt, max_tokens, temperature)
    return resp_a, resp_b


def build_demo():
    """Build the Gradio interface."""
    available = [name for name, cfg in DEMO_MODELS.items()
                 if (PROJECT_ROOT / cfg["adapter"]).exists()]

    if not available:
        print("No trained models found! Run the training phases first.")
        return None

    with gr.Blocks(title="RLHF Pipeline Demo") as demo:
        gr.Markdown("# RLHF Pipeline Demo")
        gr.Markdown("Compare SFT baseline models against DPO-aligned variants.")

        with gr.Tab("Single Model"):
            model_select = gr.Dropdown(available, value=available[0], label="Model")
            prompt_input = gr.Textbox(label="Your prompt", lines=3,
                                      placeholder="Ask anything...")
            with gr.Row():
                max_tok = gr.Slider(50, 512, value=256, step=10, label="Max tokens")
                temp = gr.Slider(0.1, 1.5, value=0.7, step=0.1, label="Temperature")
            gen_btn = gr.Button("Generate")
            output = gr.Textbox(label="Response", lines=10)
            gen_btn.click(generate, [model_select, prompt_input, max_tok, temp], output)

        with gr.Tab("Compare Two Models"):
            with gr.Row():
                model_a = gr.Dropdown(available, value=available[0], label="Model A")
                model_b = gr.Dropdown(available,
                                      value=available[1] if len(available) > 1 else available[0],
                                      label="Model B")
            prompt_comp = gr.Textbox(label="Prompt", lines=3,
                                     placeholder="Same prompt goes to both models...")
            with gr.Row():
                max_tok2 = gr.Slider(50, 512, value=256, step=10, label="Max tokens")
                temp2 = gr.Slider(0.1, 1.5, value=0.7, step=0.1, label="Temperature")
            comp_btn = gr.Button("Compare")
            with gr.Row():
                out_a = gr.Textbox(label="Model A Response", lines=10)
                out_b = gr.Textbox(label="Model B Response", lines=10)
            comp_btn.click(compare_models,
                           [prompt_comp, model_a, model_b, max_tok2, temp2],
                           [out_a, out_b])

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive demo")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create public link")
    args = parser.parse_args()

    demo = build_demo()
    if demo:
        demo.launch(server_port=args.port, share=args.share)
