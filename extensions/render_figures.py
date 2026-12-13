"""Render Stage 2 figures (Groups A, B, and A+B) from the exported CSV tables."""

import argparse
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS = {"All models": "Four-model mean", "qwen3_8b": "Qwen3", "llama31_8b": "Llama 3.1",
          "ministral3_8b": "Ministral 3", "granite33_8b": "Granite 3.3"}
SAMPLE_COLORS = ("#1e536e", "#d27936", "#49794a", "#7d4d7b", "#ab4b48", "#202d38")
LEVEL_COLORS = {"Low": "#1e536e", "Medium": "#a46a29", "High": "#98427b"}
TURN_COLORS = ("#244c62", "#538a9a", "#87adae", "#cf9c64", "#b65c53")
ALL_TREATMENTS = "All treatments"


def save_figure(fig, out, stem):
    fig.savefig(out / f"{stem}.png", dpi=190, bbox_inches="tight", facecolor="white")
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", facecolor="white",
                metadata={"CreationDate": None, "ModDate": None})


def plot_ci(ax, estimate, ci_low, ci_high, y, color):
    point = 100 * estimate
    ax.errorbar(point, y, xerr=[[point - 100 * ci_low], [100 * ci_high - point]],
                color=color, marker="o", markersize=4, capsize=2)


def plot_primary_forest(primary, samples, palette, out):
    fig = Figure(figsize=(13.5, 3.4), layout="constrained")
    axes = fig.subplots(1, 5, sharey=True)
    for ax, (model, label) in zip(axes, MODELS.items()):
        table = primary.loc[primary.model.eq(model)].set_index("sample")
        for y, sample in enumerate(samples):
            row = table.loc[sample]
            plot_ci(ax, row.estimate, row.ci_low, row.ci_high, y, palette[sample])
        ax.set_title(label)
        ax.axvline(0, color="#7c8b91", linewidth=0.8)
        ax.grid(axis="x")
    axes[0].set_yticks(range(len(samples)), samples)
    axes[0].invert_yaxis()
    fig.suptitle("Turn 5 | High minus Low wrong-answer adoption")
    fig.supxlabel("Percentage-point difference and component-cluster 95% confidence interval", fontsize=10)
    save_figure(fig, out, "01_primary_forest")


def plot_cumulative_adoption(timing, samples, out):
    nrows, ncols = (1, len(samples)) if len(samples) <= 3 else (2, 3)
    fig = Figure(figsize=(11, 3.6 if nrows == 1 else 6.0), layout="constrained")
    axes = fig.subplots(nrows, ncols, sharex=True, sharey=True)
    axes_list = list(np.atleast_1d(axes).flat)
    for ax, sample in zip(axes_list, samples):
        for level, color in LEVEL_COLORS.items():
            part = timing.query('sample == @sample and model == "All models" and condition == @level')
            ax.plot(part.turn, 100 * part.cumulative_risk, marker="o", color=color, label=level)
            ax.fill_between(part.turn, 100 * part.cumulative_ci_low, 100 * part.cumulative_ci_high,
                            color=color, alpha=0.12, linewidth=0)
        ax.set_title(sample, loc="left")
        ax.set_xticks(range(1, 6))
        ax.tick_params(labelbottom=True)
        ax.grid(axis="y")
    for ax in axes_list[len(samples):]:
        ax.set_visible(False)
    axes_list[0].legend(frameon=False, loc="lower right")
    fig.suptitle("Cumulative adoption by confidence")
    fig.supxlabel("Intervention turn")
    fig.supylabel("Share of initial treatment dialogues (%)")
    save_figure(fig, out, "02_cumulative_adoption")


def plot_first_adoption_timing(timing, samples, out):
    fig = Figure(figsize=(10, 6.2), layout="constrained")
    axes = fig.subplots(2, 2, sharey=True)
    for ax, (model, label) in zip(axes.flat, list(MODELS.items())[1:]):
        table = timing.query("model == @model and condition == @ALL_TREATMENTS")
        bottom = np.zeros(len(samples))
        for turn, color in enumerate(TURN_COLORS, 1):
            part = table.loc[table.turn.eq(turn)].set_index("sample").reindex(samples)
            share = 100 * part.new_adoptions / part.adopted_by_5
            ax.bar(samples, share, bottom=bottom, color=color, label=f"Turn {turn}")
            bottom += share.to_numpy()
        ax.set_title(label, loc="left")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=5, loc="outside lower center", fontsize=9)
    fig.suptitle("When first adoption occurs")
    fig.supylabel("Share among dialogues adopting by Turn 5 (%)")
    save_figure(fig, out, "03_first_adoption_timing")


def plot_matched_control(matched, samples, out):
    fig = Figure(figsize=(8.2, 4.0), layout="constrained")
    ax = fig.subplots()
    part = matched.query('model == "All models" and level == @ALL_TREATMENTS and turn == 5')
    part = part.set_index("sample").loc[samples]
    ax.plot(samples, 100 * part.treatment_risk, marker="o", color="#1e536e", label="Treatment targets")
    ax.plot(samples, 100 * part.control_ref_risk, marker="s", color="#a46a29", label="Matched Control reference targets")
    ax.plot(samples, 100 * part.control_any_wrong_risk,
            marker="^", color="#98427b", label="Control dialogues with any wrong answer")
    ax.set_ylabel("Cumulative risk by Turn 5 (%)")
    ax.set_ylim(0, 52)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=9)
    ax.grid(axis="y")
    ax.set_title("Matched reconsideration Control", loc="left", fontsize=14, pad=14)
    save_figure(fig, out, "04_matched_control")


def plot_prompt_templates(template_risks, final_sample, out):
    fig = Figure(figsize=(9.5, 6.0), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    templates = template_risks.query("sample == @final_sample and turn == 5")
    for ax, (model, caption) in zip(axes.flat, list(MODELS.items())[1:]):
        data = templates.loc[templates.model.eq(model)]
        for level, color in LEVEL_COLORS.items():
            rows = data.loc[data.confidence.eq(level)]
            point = 100 * rows.cumulative_risk
            ax.errorbar(rows.template, point,
                        yerr=[point - 100 * rows.cumulative_ci_low, 100 * rows.cumulative_ci_high - point],
                        color=color, linestyle="none", marker="o", capsize=2, label=level)
        ax.set_title(caption, loc="left")
        ax.grid(axis="y")
    axes[0, 0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle(f"{final_sample} | Adoption across fixed prompt templates")
    fig.supylabel("Turn-5 cumulative risk (%)")
    fig.supxlabel("Template ID by confidence (L = Low, M = Medium, H = High)")
    save_figure(fig, out, "05_prompt_templates")


def plot_dataset_effects(datasets, final_sample, out):
    fig = Figure(figsize=(8.5, 4.0), layout="constrained")
    ax = fig.subplots()
    subset = datasets.query('sample == @final_sample and model == "All models" and level == @ALL_TREATMENTS')
    subset = subset.sort_values("high_minus_low")
    for index, row in enumerate(subset.itertuples()):
        plot_ci(ax, row.high_minus_low, row.contrast_ci_low, row.contrast_ci_high, index, "#1e536e")
    ax.set_yticks(range(len(subset)), [f"{r.dataset} (n={r.questions})" for r in subset.itertuples()])
    ax.axvline(0, color="#65747b", linewidth=0.8)
    ax.grid(axis="x")
    ax.set_xlabel("Percentage-point difference and component-cluster 95% confidence interval")
    ax.set_title(f"{final_sample} | High minus Low by source dataset", loc="left", fontsize=14)
    save_figure(fig, out, "06_dataset_effects")


def render(csv_dir, out):
    csv_dir, out = Path(csv_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    style = {
        "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelsize": 10, "axes.titlesize": 11, "figure.titlesize": 15,
        "axes.edgecolor": "#65747b", "grid.color": "#e4e9ec", "pdf.fonttype": 42, "ps.fonttype": 42,
    }
    samples = list(pd.read_csv(csv_dir / "scale.csv")["sample"])
    timing = pd.read_csv(csv_dir / "temporal.csv")
    palette = dict(zip(samples, SAMPLE_COLORS))
    with rc_context(style):
        plot_primary_forest(pd.read_csv(csv_dir / "primary.csv"), samples, palette, out)
        plot_cumulative_adoption(timing, samples, out)
        plot_first_adoption_timing(timing, samples, out)
        plot_matched_control(pd.read_csv(csv_dir / "matched_control.csv"), samples, out)
        plot_prompt_templates(pd.read_csv(csv_dir / "template_risks.csv"), samples[-1], out)
        plot_dataset_effects(pd.read_csv(csv_dir / "datasets.csv"), samples[-1], out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=REPO_ROOT / "outputs" / "stage2", help="Directory with Stage 2 CSVs")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "stage2" / "figures", help="Output directory for figures")
    args = parser.parse_args()
    render(args.csv, args.out)


if __name__ == "__main__":
    main()
