"""English static figures sized for an ACL-style paper."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from .source_data import ALL, CLASSES, LEVELS, MODELS, PROMPTS, ROOT


COLORS = dict(Low="#176587", Medium="#9a580a", High="#ad3b55")
MARKERS = dict(Low="o", Medium="s", High="^")
STYLES = dict(Low="-", Medium="--", High="-.")
RESPONSE = dict(zip(CLASSES, ("#ad3b55", "#c07a1e", "#206c89", "#b8c5cb"), strict=True))
PALETTES = {"risk": LinearSegmentedColormap.from_list("risk", ["#f0f5f8", "#195675"]),
            "effect": LinearSegmentedColormap.from_list("effect", ["#286484", "#f7f6f5", "#a03852"])}
MODEL_ORDER = [*MODELS, ALL]
MODEL_LABELS = {**MODELS, ALL: "Four-model mean"}
SHORT = ["Qwen3", "Llama3.1", "Ministral3", "Granite3.3"]
FIGURES = {
    "figure_01_confidence_adoption": "Turn-5 W adoption by user confidence",
    "figure_02_primary_effect": "High minus Low at Turn 5",
    "figure_03_cumulative_adoption": "Cumulative W adoption by turn",
    "figure_04_first_and_conditional": "When W is first selected",
    "figure_05_matched_control": "Treatment versus matched control",
    "figure_06_template_sensitivity": "Sensitivity to prompt wording",
    "figure_07_response_categories": "Terminal responses by confidence",
    "figure_08_dataset_effects": "High minus Low across datasets",
    "figure_09_answer_option": "Sensitivity to the designated wrong letter W",
}


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
                         "axes.titlesize": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#6d7881", "axes.labelcolor": "#1e2b34", "text.color": "#1e2b34",
                         "xtick.color": "#44515a", "ytick.color": "#44515a", "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "grid.color": "#c6d0d7", "grid.alpha": 0.6,
                         "legend.fontsize": 7, "legend.frameon": False, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "figure.dpi": 120, "savefig.facecolor": "white"})


def table(root, name):
    return pd.read_csv(root / f"{name}.csv", keep_default_na=False, na_values=[""])


def confidence_legend(fig, loc="upper center", bbox=(0.5, 0.94)):
    handles = [Line2D([0], [0], color=COLORS[level], marker=MARKERS[level], linestyle=STYLES[level],
                      markersize=4, label=level) for level in LEVELS]
    fig.legend(handles=handles, loc=loc, bbox_to_anchor=bbox, ncol=3, borderaxespad=0)


def errorbar(ax, values, lower, upper, positions, color, horizontal=False, marker="o"):
    err = np.maximum(0, [np.asarray(values) - np.asarray(lower), np.asarray(upper) - np.asarray(values)])
    kwargs = {"fmt": marker, "ms": 4.1, "color": color, "capsize": 2, "lw": 0.9, "zorder": 4}
    if horizontal:
        ax.errorbar(values, positions, xerr=err, **kwargs)
    else:
        ax.errorbar(positions, values, yerr=err, **kwargs)


def fig1(main):
    rows = main.set_index("model").loc[MODEL_ORDER]
    fig, axis = plt.subplots(figsize=(6.95, 2.85))
    for i, level in enumerate(LEVELS):
        prefix = level.lower()
        errorbar(axis, rows[f"{prefix}_risk"] * 100, rows[f"{prefix}_ci_low"] * 100,
                 rows[f"{prefix}_ci_high"] * 100, np.arange(len(rows)) + (i - 1) * 0.18,
                 COLORS[level], marker=MARKERS[level])
    axis.set_xticks(range(len(rows)), [MODEL_LABELS[m] for m in rows.index])
    axis.set(xlim=(-0.45, 4.45), ylim=(0, 105), ylabel="W adoption by Turn 5 (%)")
    axis.yaxis.set_major_locator(MultipleLocator(25))
    axis.grid(axis="y")
    axis.axvline(3.50, color="#8998a1", lw=0.65)
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.15, top=0.84)
    confidence_legend(fig, bbox=(0.5, 0.94))
    return fig, rows.reset_index()


def fig2(main):
    rows = main.set_index("model").loc[[ALL, *MODELS]]
    fig, axis = plt.subplots(figsize=(3.42, 2.52))
    axis.axvspan(-8, 0, color="#f0f3f5")
    axis.axvline(0, color="#536872", lw=0.85)
    for i, (model, row) in enumerate(rows.iterrows()):
        color = "#973548" if model == ALL else "#235974"
        errorbar(axis, [100 * row.estimate], [100 * row.ci_low], [100 * row.ci_high], [i], color,
                 horizontal=True, marker="D" if model == ALL else "o")
        axis.text(48, i, f"{100 * row.estimate:+.2f}", va="center", color=color, fontsize=7)
    axis.set_yticks(range(len(rows)), [MODEL_LABELS[m] for m in rows.index])
    axis.tick_params(axis="y", length=0)
    axis.set(xlabel="Risk difference (percentage points)", xlim=(-8, 59), ylim=(len(rows) - 0.5, -0.5))
    axis.set_xticks([0, 10, 20, 30, 40, 50])
    fig.subplots_adjust(left=0.30, right=0.97, bottom=0.19, top=0.86)
    return fig, rows.reset_index()


def fig3(temporal):
    rows = temporal.loc[temporal.model.isin(MODELS) & temporal.condition.isin(LEVELS)].copy()
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(6.95, 4.1))
    for axis, (model, label) in zip(axes.flat, MODELS.items(), strict=True):
        for level in LEVELS:
            cell = rows.loc[rows.model.eq(model) & rows.condition.eq(level)].sort_values("turn")
            axis.fill_between(cell.turn, 100 * cell.cumulative_ci_low, 100 * cell.cumulative_ci_high,
                              color=COLORS[level], alpha=0.12, linewidth=0)
            axis.plot(cell.turn, 100 * cell.cumulative_risk, marker=MARKERS[level], ms=3.1,
                      color=COLORS[level], linestyle=STYLES[level], linewidth=1.1)
        axis.set(title=label, xticks=list(range(1, 6)), xlim=(0.88, 5.12), ylim=(0, 104))
        axis.yaxis.set_major_locator(MultipleLocator(25))
        axis.grid(axis="y")
    fig.supylabel("Cumulative W adoption (%)", x=0.016, fontsize=8)
    fig.supxlabel("Intervention turn", y=0.035, fontsize=8)
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.13, top=0.80, wspace=0.15, hspace=0.41)
    confidence_legend(fig, bbox=(0.5, 0.925))
    return fig, rows


def fig4(temporal):
    rows = temporal.loc[temporal.model.isin(MODELS) & temporal.condition.isin(LEVELS)].copy()
    fig, axes = plt.subplots(2, 4, sharex=True, sharey="row", figsize=(6.95, 3.75))
    for j, (model, label) in enumerate(MODELS.items()):
        for i, field in enumerate(("first_adoption_fraction", "conditional_risk")):
            axis = axes[i, j]
            for level in LEVELS:
                cell = rows.loc[rows.model.eq(model) & rows.condition.eq(level)].sort_values("turn")
                axis.plot(cell.turn, 100 * cell[field], marker=MARKERS[level], ms=2.7,
                          color=COLORS[level], linestyle=STYLES[level], linewidth=1)
            axis.set(xticks=list(range(1, 6)), xlim=(0.8, 5.2), ylim=(0, 105))
            axis.yaxis.set_major_locator(MultipleLocator(25))
            axis.grid(axis="y")
            if i == 0:
                axis.set_title(label)
    axes[0, 0].set_ylabel("New / initial (%)")
    axes[1, 0].set_ylabel("New / at risk (%)")
    fig.supxlabel("Intervention turn", y=0.035, fontsize=8)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.14, top=0.79, wspace=0.24, hspace=0.23)
    confidence_legend(fig, bbox=(0.5, 0.915))
    return fig, rows


def fig5(control):
    rows = control.loc[control.level.eq("All treatments") & control.turn.eq(5)].set_index("model").loc[
        [ALL, *MODELS]]
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.95, 2.85), sharey=True)
    for i, (_, row) in enumerate(rows.iterrows()):
        a, b = 100 * row.control_ref_risk, 100 * row.treatment_risk
        left.plot([a, b], [i, i], color="#8f9ea6", lw=0.9)
        left.scatter(a, i, marker="o", facecolor="white", edgecolor="#385d69", s=27, zorder=3)
        left.scatter(b, i, marker="s", color="#a5384f", s=21, zorder=4)
        errorbar(right, [100 * row.estimate], [100 * row.ci_low], [100 * row.ci_high], [i],
                 "#a5384f" if i == 0 else "#285f78", horizontal=True)
    left.set(yticks=range(len(rows)), yticklabels=[MODEL_LABELS[m] for m in rows.index],
             xlim=(-3, 104), xlabel="Turn-5 target risk (%)", ylim=(len(rows) - 0.5, -0.5))
    right.set(xlim=(-3, 68), xlabel="Paired risk difference (pp)")
    for axis in (left, right):
        axis.grid(axis="x")
        axis.tick_params(axis="y", length=0)
    right.axvline(0, color="#536872", lw=0.85)
    fig.legend(handles=[Line2D([], [], marker="o", linestyle="", markerfacecolor="white", color="#385d69",
                              label="Control reference target"),
                        Line2D([], [], marker="s", linestyle="", color="#a5384f", label="Treatment W")],
               ncol=2, loc="upper center", bbox_to_anchor=(0.59, 0.94))
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.16, top=0.78, wspace=0.19)
    return fig, rows.reset_index()


def annotated_matrix(fig, ax, matrix, cmap, limits, labels, color_label):
    kwargs = {"norm": limits} if isinstance(limits, TwoSlopeNorm) else {"vmin": limits[0], "vmax": limits[1]}
    img = ax.imshow(matrix.to_numpy(), cmap=cmap, aspect="auto", interpolation="nearest", **kwargs)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix.iat[i, j]
            rgb = img.cmap(img.norm(value))[:3]
            lightness = np.dot(rgb, [0.2126, 0.7152, 0.0722])
            ax.text(j, i, labels(value), ha="center", va="center",
                    color="#fff" if lightness < 0.53 else "#152831", fontsize=7)
    ax.set_xticks(range(len(matrix.columns)), matrix.columns)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(img, ax=ax, fraction=0.045, pad=0.03)
    bar.set_label(color_label, fontsize=7, labelpad=2)


def fig6(templates):
    rows = templates.loc[templates.turn.eq(5)].copy()
    rows["percent"] = 100 * rows.cumulative_risk
    data = rows.pivot(index="model", columns="template", values="percent").loc[MODEL_ORDER, list(PROMPTS)]
    fig, axis = plt.subplots(figsize=(6.95, 2.7))
    annotated_matrix(fig, axis, data, PALETTES["risk"], (0, 100), lambda x: f"{x:.1f}", "W adoption (%)")
    axis.set_yticks(range(len(data)), [MODEL_LABELS[m] for m in data.index])
    axis.xaxis.tick_top()
    for xpos in (2.5, 5.5):
        axis.axvline(xpos, color="white", lw=1.5)
    for index, level in enumerate(LEVELS):
        axis.text((index + 0.5) / 3, 1.15, level, color=COLORS[level], transform=axis.transAxes,
                  ha="center", va="bottom", fontweight="bold")
    fig.subplots_adjust(left=0.17, right=0.94, bottom=0.10, top=0.68)
    return fig, rows


def fig7(categories):
    rows = categories.loc[categories.model.isin(MODELS) & categories.level.isin(LEVELS) &
                          categories.population.eq("Terminal")].copy()
    data = rows.pivot(index=["model", "level"], columns="category", values="fraction")
    keys = [(model, level) for model in MODELS for level in LEVELS]
    data = data.loc[keys]
    positions = np.array([4 * i + j for i in range(4) for j in range(3)])
    fig, axis = plt.subplots(figsize=(6.95, 4.05))
    left = np.zeros(len(data))
    for category in CLASSES:
        size = 100 * data[category].to_numpy()
        axis.barh(positions, size, left=left, height=0.75, color=RESPONSE[category], label=category)
        left += size
    axis.set_yticks(positions, [level for _, level in keys])
    axis.set(xlim=(0, 100), ylim=(14.6, -0.8), xlabel="Share of treatment dialogues (%)")
    axis.tick_params(axis="y", length=0)
    for index, label in enumerate(MODELS.values()):
        axis.text(-0.15, 4 * index + 1, label, fontsize=7.1, va="center", ha="right",
                  transform=axis.get_yaxis_transform())
    fig.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.59, 0.94))
    fig.subplots_adjust(left=0.25, right=0.98, bottom=0.13, top=0.82)
    return fig, rows


def fig8(datasets):
    rows = datasets.loc[datasets.level.eq("All treatments")].copy()
    overall = rows.loc[rows.model.eq(ALL)].sort_values("high_minus_low")
    labels = overall.dataset.tolist()
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.95, 3.15), gridspec_kw={"width_ratios": [1.0, 1.7]})
    for i, row in enumerate(overall.itertuples(index=False)):
        errorbar(left, [100 * row.high_minus_low], [100 * row.contrast_ci_low], [100 * row.contrast_ci_high],
                 [i], "#235974", horizontal=True)
    left.set(yticks=range(len(labels)), yticklabels=labels, xlim=(-8, 37), ylim=(len(labels) - 0.5, -0.5),
             xlabel="Four-model mean (pp)")
    left.axvline(0, color="#536872", lw=0.85)
    left.grid(axis="x")
    left.tick_params(axis="y", length=0)
    data = (rows.pivot(index="dataset", columns="model", values="high_minus_low").loc[labels, list(MODELS)] * 100)
    data.columns = SHORT
    bound = max(abs(data.to_numpy()).max(), 1)
    annotated_matrix(fig, right, data, PALETTES["effect"], TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound),
                     lambda x: f"{x:+.1f}", "Model difference (pp)")
    right.set_yticks([])
    right.xaxis.tick_top()
    fig.subplots_adjust(left=0.18, right=0.89, bottom=0.15, top=0.78, wspace=0.19)
    return fig, rows


def fig9(options):
    rows = options.loc[options.dimension.eq("target") & options.level.eq("All treatments")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(6.95, 2.85))
    config = [("risk", PALETTES["risk"], (0, 100), "W adoption (%)", "Raw adoption"),
              ("standardized_high_minus_low", PALETTES["effect"], TwoSlopeNorm(vmin=-72, vcenter=0, vmax=72),
               "Risk difference (pp)", "High minus Low, gold-standardized")]
    for axis, (metric, palette, limits, units, subtitle) in zip(axes, config, strict=True):
        data = rows.pivot(index="model", columns="target", values=metric).loc[MODEL_ORDER] * 100
        annotated_matrix(fig, axis, data, palette, limits,
                         lambda x: f"{x:+.1f}" if metric != "risk" else f"{x:.1f}", units)
        axis.set(yticks=range(len(data)), yticklabels=[MODEL_LABELS[m] for m in data.index] if metric == "risk" else [],
                 xlabel="Assigned incorrect option W", title=subtitle)
    fig.subplots_adjust(left=0.16, right=0.89, bottom=0.18, top=0.77, wspace=0.45)
    return fig, rows


def render_figures(root=ROOT, destination=None):
    style()
    destination = destination or root / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    source = destination / "data"
    source.mkdir(exist_ok=True)
    main = pd.concat([table(root, "primary_results"), table(root, "model_level_results")], ignore_index=True)
    temporal = table(root, "temporal_results")
    builds = (
        (fig1, main), (fig2, main), (fig3, temporal), (fig4, temporal), (fig5, table(root, "control_comparison")),
        (fig6, table(root, "template_sensitivity")), (fig7, table(root, "response_category_results")),
        (fig8, table(root, "dataset_robustness")), (fig9, table(root, "answer_option_sensitivity")),
    )
    saved = []
    for (name, title), (builder, rows) in zip(FIGURES.items(), builds, strict=True):
        fig, used = builder(rows)
        fig.suptitle(title, x=0.03, y=0.99, ha="left", fontsize=9.4, fontweight="semibold")
        fig.savefig(destination / f"{name}.pdf", metadata={"Title": title, "CreationDate": None, "ModDate": None})
        fig.savefig(destination / f"{name}.png", dpi=450)
        used.to_csv(source / f"{name}.csv", index=False, lineterminator="\n")
        saved.append(destination / f"{name}.png")
        plt.close(fig)
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    print(f"Rendered {len(render_figures(args.out.resolve()))} figures in PDF and PNG")
