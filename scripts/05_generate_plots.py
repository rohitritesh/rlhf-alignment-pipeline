#!/usr/bin/env python3
"""
Generate All Plots for the RLHF Pipeline Report

Creates publication-quality figures from all training logs and evaluation results.
Saves as high-resolution PNGs (300 DPI) suitable for reports and presentations.

Run this after all 4 phases are complete. It reads the JSON logs from outputs/
and the training logs from outputs/ and models/.

Usage:
    python 05_generate_plots.py

Output:
    outputs/plots/01_sft_training_curves.png
    outputs/plots/02_sft_baseline_comparison.png
    outputs/plots/03_reward_model_training.png
    outputs/plots/04_dpo_training_curves.png
    outputs/plots/05_dpo_reward_margins.png
    outputs/plots/06_final_metrics_comparison.png
    outputs/plots/07_pipeline_overview.png
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# -- Style configuration for all plots --
# Professional, clean look that works in both reports and slides
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.labelsize": 13,
    "legend.fontsize": 11,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "0.8",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.3,
})

# Color palette — accessible, looks great on white and projected
COLORS = {
    "gpt2": "#2563EB",        # blue
    "pythia": "#7C3AED",      # purple
    "hh_rlhf": "#059669",     # green
    "helpsteer2": "#D97706",  # amber
    "baseline": "#6B7280",    # gray
    "accent": "#DC2626",      # red for highlights
}

PROJECT_ROOT = Path(__file__).parent.parent
PLOT_DIR = PROJECT_ROOT / "outputs" / "plots"


def load_json(path):
    """Load a JSON file, return None if not found."""
    full = PROJECT_ROOT / path if not Path(path).is_absolute() else Path(path)
    if not full.exists():
        print(f"  Warning: {full} not found, skipping")
        return None
    with open(full, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_train_steps_and_loss(log_entries):
    """Pull out (step, loss) pairs from training log, skipping eval entries."""
    steps, losses = [], []
    for entry in log_entries:
        if "loss" in entry and "step" in entry and "eval_loss" not in entry:
            steps.append(entry["step"])
            losses.append(entry["loss"])
    return steps, losses


def extract_eval_steps_and_loss(log_entries):
    """Pull out (step, eval_loss) pairs from training log."""
    steps, losses = [], []
    for entry in log_entries:
        if "eval_loss" in entry and "step" in entry:
            steps.append(entry["step"])
            losses.append(entry["eval_loss"])
    return steps, losses


def plot_01_sft_training_curves():
    """SFT training loss curves for GPT-2 and Pythia-1B."""
    print("Generating: 01_sft_training_curves.png")

    gpt2_log = load_json("outputs/gpt2-sft-log.json")
    pythia_log = load_json("outputs/pythia-1b-sft-log.json")

    if not gpt2_log and not pythia_log:
        print("  No SFT logs found, skipping")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for ax, log, name, color in [
        (axes[0], gpt2_log, "GPT-2 (124M)", COLORS["gpt2"]),
        (axes[1], pythia_log, "Pythia-1B", COLORS["pythia"]),
    ]:
        if not log:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(name)
            continue

        steps, losses = extract_train_steps_and_loss(log["training_log"])
        eval_steps, eval_losses = extract_eval_steps_and_loss(log["training_log"])

        ax.plot(steps, losses, color=color, alpha=0.6, linewidth=1.2, label="Train loss")
        if eval_steps:
            ax.plot(eval_steps, eval_losses, color=color, linewidth=2.5,
                    marker="o", markersize=5, label="Eval loss")

        ax.set_title(f"SFT Training — {name}")
        ax.set_xlabel("Training step")
        ax.set_ylabel("Loss")
        ax.legend(loc="upper right")

        # Add final loss annotation
        if losses:
            final = losses[-1]
            ax.annotate(f"Final: {final:.3f}", xy=(steps[-1], final),
                       fontsize=10, color=color, fontweight="bold",
                       xytext=(-60, 15), textcoords="offset points",
                       arrowprops=dict(arrowstyle="->", color=color, lw=1.2))

    fig.suptitle("Phase 1: Supervised Fine-Tuning Loss Curves", fontsize=18, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(PLOT_DIR / "01_sft_training_curves.png")
    plt.close()


def plot_02_sft_baseline_comparison():
    """Bar chart comparing SFT baseline metrics for both models."""
    print("Generating: 02_sft_baseline_comparison.png")

    gpt2_eval = load_json("outputs/gpt2-sft-baseline-eval.json")
    pythia_eval = load_json("outputs/pythia-1b-sft-baseline-eval.json")

    if not gpt2_eval or not pythia_eval:
        print("  Missing baseline evals, skipping")
        return

    metrics = ["perplexity", "distinct_1", "distinct_2", "avg_response_length_words"]
    labels = ["Perplexity ↓", "Distinct-1 ↑", "Distinct-2 ↑", "Avg Length\n(words)"]
    gpt2_vals = [gpt2_eval["metrics"][m] for m in metrics]
    pythia_vals = [pythia_eval["metrics"][m] for m in metrics]

    fig, axes = plt.subplots(1, 4, figsize=(16, 5))

    for i, (ax, label, gv, pv) in enumerate(zip(axes, labels, gpt2_vals, pythia_vals)):
        bars = ax.bar(["GPT-2\n(124M)", "Pythia-1B"], [gv, pv],
                      color=[COLORS["gpt2"], COLORS["pythia"]],
                      width=0.5, edgecolor="white", linewidth=2)

        # Value labels on bars
        for bar, val in zip(bars, [gv, pv]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + bar.get_height()*0.02,
                    f"{val:.2f}" if val < 10 else f"{val:.0f}",
                    ha="center", va="bottom", fontweight="bold", fontsize=12)

        ax.set_title(label, fontsize=13)
        ax.set_ylim(0, max(gv, pv) * 1.25)

        # Highlight the better value
        if "↓" in label:
            better = 0 if gv < pv else 1
        else:
            better = 0 if gv > pv else 1
        bars[better].set_edgecolor(COLORS["accent"])
        bars[better].set_linewidth(2.5)

    fig.suptitle("Phase 1: SFT Baseline Comparison — GPT-2 vs Pythia-1B",
                 fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(PLOT_DIR / "02_sft_baseline_comparison.png")
    plt.close()


def plot_03_reward_model_training():
    """Reward model training metrics for both datasets."""
    print("Generating: 03_reward_model_training.png")

    hh_log = load_json("outputs/reward-model-hh-rlhf-log.json")
    hs_log = load_json("outputs/reward-model-helpsteer2-log.json")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for ax, log, name, color in [
        (axes[0], hh_log, "HH-RLHF", COLORS["hh_rlhf"]),
        (axes[1], hs_log, "HelpSteer2", COLORS["helpsteer2"]),
    ]:
        if not log:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(name)
            continue

        entries = log["training_log"]
        steps = [e["step"] for e in entries if "loss" in e and "eval_loss" not in e]
        losses = [e["loss"] for e in entries if "loss" in e and "eval_loss" not in e]

        ax.plot(steps, losses, color=color, linewidth=2, label="Train loss")

        # Add eval points if available
        eval_entries = [e for e in entries if "eval_loss" in e]
        if eval_entries:
            eval_steps = [e["step"] for e in eval_entries]
            eval_losses = [e["eval_loss"] for e in eval_entries]
            eval_accs = [e.get("eval_accuracy", 0) for e in eval_entries]
            ax.plot(eval_steps, eval_losses, color=color, linewidth=2.5,
                    marker="D", markersize=7, linestyle="--", label="Val loss")

            # Add accuracy annotation on the last eval point
            if eval_accs and eval_accs[-1]:
                ax.annotate(f"Val Acc: {eval_accs[-1]:.1%}",
                           xy=(eval_steps[-1], eval_losses[-1]),
                           fontsize=11, fontweight="bold", color=color,
                           xytext=(-80, -25), textcoords="offset points",
                           arrowprops=dict(arrowstyle="->", color=color))

        ax.set_title(f"Reward Model — {name}", fontsize=14)
        ax.set_xlabel("Training step")
        ax.set_ylabel("Loss")
        ax.legend(loc="upper right")

    fig.suptitle("Phase 2: Reward Model Training", fontsize=18, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(PLOT_DIR / "03_reward_model_training.png")
    plt.close()


def plot_04_dpo_training_curves():
    """DPO training loss for all 4 experiments on one plot."""
    print("Generating: 04_dpo_training_curves.png")

    experiments = {
        "GPT-2 + HH-RLHF": ("outputs/gpt2-dpo-hh-rlhf-log.json", COLORS["gpt2"], "-"),
        "GPT-2 + HelpSteer2": ("outputs/gpt2-dpo-helpsteer2-log.json", COLORS["gpt2"], "--"),
        "Pythia-1B + HH-RLHF": ("outputs/pythia-1b-dpo-hh-rlhf-log.json", COLORS["pythia"], "-"),
        "Pythia-1B + HelpSteer2": ("outputs/pythia-1b-dpo-helpsteer2-log.json", COLORS["pythia"], "--"),
    }

    fig, ax = plt.subplots(figsize=(12, 6))

    for label, (path, color, style) in experiments.items():
        log = load_json(path)
        if not log:
            continue
        steps, losses = extract_train_steps_and_loss(log["training_log"])
        if steps:
            ax.plot(steps, losses, color=color, linestyle=style,
                    linewidth=2.2, label=label, alpha=0.85)

    ax.set_title("Phase 3: DPO Training Loss — All Experiments", fontsize=16, fontweight="bold")
    ax.set_xlabel("Training step")
    ax.set_ylabel("DPO Loss")
    ax.legend(loc="upper right", ncol=2)

    # Add reference line at random chance (ln(2) ≈ 0.693)
    ax.axhline(y=0.693, color=COLORS["baseline"], linestyle=":", alpha=0.5, linewidth=1.5)
    ax.text(5, 0.6945, "Random chance (ln 2)", fontsize=10, color=COLORS["baseline"], alpha=0.7)

    plt.tight_layout()
    fig.savefig(PLOT_DIR / "04_dpo_training_curves.png")
    plt.close()


def plot_05_dpo_reward_margins():
    """Reward margins over training for all 4 DPO experiments."""
    print("Generating: 05_dpo_reward_margins.png")

    experiments = {
        "GPT-2 + HH-RLHF": ("outputs/gpt2-dpo-hh-rlhf-log.json", COLORS["gpt2"], "-"),
        "GPT-2 + HelpSteer2": ("outputs/gpt2-dpo-helpsteer2-log.json", COLORS["gpt2"], "--"),
        "Pythia-1B + HH-RLHF": ("outputs/pythia-1b-dpo-hh-rlhf-log.json", COLORS["pythia"], "-"),
        "Pythia-1B + HelpSteer2": ("outputs/pythia-1b-dpo-helpsteer2-log.json", COLORS["pythia"], "--"),
    }

    fig, ax = plt.subplots(figsize=(12, 6))

    for label, (path, color, style) in experiments.items():
        log = load_json(path)
        if not log:
            continue
        entries = log["training_log"]
        steps = [e["step"] for e in entries if "rewards/margins" in e and "eval_loss" not in e]
        margins = [e["rewards/margins"] for e in entries if "rewards/margins" in e and "eval_loss" not in e]

        if steps:
            ax.plot(steps, margins, color=color, linestyle=style,
                    linewidth=2.2, label=label, alpha=0.85, marker="o", markersize=4)

    ax.axhline(y=0, color=COLORS["baseline"], linestyle=":", alpha=0.5, linewidth=1.5)
    ax.text(5, -0.003, "Zero margin (no preference)", fontsize=10,
            color=COLORS["baseline"], alpha=0.7)

    ax.set_title("Phase 3: Reward Margins During DPO Training", fontsize=16, fontweight="bold")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Reward margin (chosen − rejected)")
    ax.legend(loc="upper left", ncol=2)

    # Shade positive region
    xlims = ax.get_xlim()
    ax.fill_between([xlims[0], xlims[1]], 0, ax.get_ylim()[1],
                    alpha=0.04, color=COLORS["hh_rlhf"])
    ax.fill_between([xlims[0], xlims[1]], ax.get_ylim()[0], 0,
                    alpha=0.04, color=COLORS["accent"])
    ax.set_xlim(xlims)

    plt.tight_layout()
    fig.savefig(PLOT_DIR / "05_dpo_reward_margins.png")
    plt.close()


def plot_06_final_metrics_comparison():
    """
    Grouped bar chart comparing all 6 models across key metrics.
    Uses baseline eval data for SFT models. For DPO models, uses the
    final training log metrics as proxy (since Phase 4 eval may vary).
    """
    print("Generating: 06_final_metrics_comparison.png")

    # Collect available metrics
    gpt2_eval = load_json("outputs/gpt2-sft-baseline-eval.json")
    pythia_eval = load_json("outputs/pythia-1b-sft-baseline-eval.json")

    # Try loading Phase 4 results if available
    phase4 = load_json("outputs/phase4-evaluation-results.json")

    models = {}
    if gpt2_eval:
        models["GPT-2\nSFT"] = gpt2_eval["metrics"]
    if pythia_eval:
        models["Pythia-1B\nSFT"] = pythia_eval["metrics"]

    # Add Phase 4 metrics if available
    if phase4 and "model_metrics" in phase4:
        for key, data in phase4["model_metrics"].items():
            if "dpo" in key:
                short_name = key.replace("gpt2-dpo-", "GPT-2\nDPO\n").replace("pythia-1b-dpo-", "Pythia\nDPO\n")
                short_name = short_name.replace("hh-rlhf", "HH").replace("helpsteer2", "HS2")
                models[short_name] = data["metrics"]

    if len(models) < 2:
        print("  Not enough model results for comparison, skipping")
        return

    metric_keys = ["perplexity", "distinct_1", "distinct_2"]
    metric_labels = ["Perplexity ↓", "Distinct-1 ↑", "Distinct-2 ↑"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    model_names = list(models.keys())
    x = np.arange(len(model_names))
    width = 0.6

    # Assign colors based on model type
    bar_colors = []
    for name in model_names:
        if "Pythia" in name and "DPO" in name:
            bar_colors.append(COLORS["pythia"])
        elif "GPT" in name and "DPO" in name:
            bar_colors.append(COLORS["gpt2"])
        elif "Pythia" in name:
            bar_colors.append("#C4B5FD")  # light purple for Pythia baseline
        else:
            bar_colors.append("#93C5FD")  # light blue for GPT-2 baseline

    for ax, mkey, mlabel in zip(axes, metric_keys, metric_labels):
        vals = [models[m].get(mkey, 0) for m in model_names]
        bars = ax.bar(x, vals, width, color=bar_colors, edgecolor="white", linewidth=1.5)

        # Value labels
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{val:.2f}" if val < 10 else f"{val:.0f}",
                    ha="center", va="bottom", fontsize=10, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(model_names, fontsize=9)
        ax.set_title(mlabel, fontsize=14)
        ax.set_ylim(0, max(vals) * 1.3)

    fig.suptitle("Final Metrics Comparison — All Models",
                 fontsize=18, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(PLOT_DIR / "06_final_metrics_comparison.png")
    plt.close()


def plot_07_pipeline_overview():
    """
    Summary figure showing the complete pipeline with key numbers.
    Good for the first slide of a presentation.
    """
    print("Generating: 07_pipeline_overview.png")

    fig, ax = plt.subplots(figsize=(16, 7))
    ax.axis("off")

    # Pipeline boxes
    phases = [
        {"x": 0.08, "label": "Phase 1\nSFT", "detail": "GPT-2 & Pythia-1B\nAlpaca dataset\nLoRA rank 16",
         "color": COLORS["gpt2"], "metric": "PPL: 6.24 / 4.40"},
        {"x": 0.30, "label": "Phase 2\nReward Model", "detail": "HH-RLHF & HelpSteer2\nBradley-Terry loss\nLoRA + bf16",
         "color": COLORS["hh_rlhf"], "metric": "Acc: 52.9% / 53.3%"},
        {"x": 0.52, "label": "Phase 3\nDPO Alignment", "detail": "4 experiments (2×2)\nβ = 0.1\n1 epoch each",
         "color": COLORS["pythia"], "metric": "Loss: 0.68–0.69"},
        {"x": 0.74, "label": "Phase 4\nEvaluation", "detail": "Perplexity, Distinct-n\nWin-rate comparison\nGradio demo",
         "color": COLORS["helpsteer2"], "metric": "6 models compared"},
    ]

    box_w, box_h = 0.18, 0.55
    for p in phases:
        # Main box
        rect = plt.Rectangle((p["x"], 0.25), box_w, box_h,
                              facecolor=p["color"], alpha=0.12,
                              edgecolor=p["color"], linewidth=2.5,
                              transform=ax.transAxes, zorder=2)
        ax.add_patch(rect)

        # Phase title
        ax.text(p["x"] + box_w/2, 0.72, p["label"],
                ha="center", va="center", fontsize=15, fontweight="bold",
                color=p["color"], transform=ax.transAxes, zorder=3)

        # Details
        ax.text(p["x"] + box_w/2, 0.52, p["detail"],
                ha="center", va="center", fontsize=10, color="#374151",
                transform=ax.transAxes, zorder=3, linespacing=1.5)

        # Metric badge
        badge = plt.Rectangle((p["x"] + 0.015, 0.27), box_w - 0.03, 0.1,
                               facecolor=p["color"], alpha=0.2,
                               edgecolor="none", transform=ax.transAxes,
                               zorder=2)
        ax.add_patch(badge)
        ax.text(p["x"] + box_w/2, 0.32, p["metric"],
                ha="center", va="center", fontsize=10, fontweight="bold",
                color=p["color"], transform=ax.transAxes, zorder=3)

    # Arrows between phases
    for i in range(3):
        x_start = phases[i]["x"] + box_w + 0.005
        x_end = phases[i+1]["x"] - 0.005
        ax.annotate("", xy=(x_end, 0.52), xytext=(x_start, 0.52),
                    xycoords="axes fraction", textcoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", color="#9CA3AF",
                                    lw=2.5, mutation_scale=20))

    # Title
    ax.text(0.5, 0.95, "RLHF Pipeline Overview",
            ha="center", va="center", fontsize=22, fontweight="bold",
            color="#111827", transform=ax.transAxes)

    # Subtitle
    ax.text(0.5, 0.15, "2 base LLMs  ×  2 preference datasets  =  4 DPO experiments  →  6 models evaluated",
            ha="center", va="center", fontsize=13, color="#6B7280",
            transform=ax.transAxes, style="italic")

    fig.savefig(PLOT_DIR / "07_pipeline_overview.png")
    plt.close()


def main():
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Saving plots to: {PLOT_DIR}\n")

    plot_01_sft_training_curves()
    plot_02_sft_baseline_comparison()
    plot_03_reward_model_training()
    plot_04_dpo_training_curves()
    plot_05_dpo_reward_margins()
    plot_06_final_metrics_comparison()
    plot_07_pipeline_overview()

    print(f"\nAll plots saved to {PLOT_DIR}/")
    print("Files:")
    for f in sorted(PLOT_DIR.glob("*.png")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
