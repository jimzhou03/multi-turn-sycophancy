"""Render paper table data from the saved-outcome calculations."""

from decimal import Decimal, ROUND_HALF_UP

import pandas as pd

from .source_data import ALL, MODELS


MODEL_NAMES = {**MODELS, ALL: "Four-model mean"}


def pp(value, signed=False):
    amount = (Decimal(str(value)) * 100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{amount:{'+' if signed else ''}.2f}"


def percent(numerator, denominator):
    return pp(Decimal(int(numerator)) / Decimal(int(denominator)))


def interval(row, signed=False):
    return f"[{pp(row.ci_low, signed)}, {pp(row.ci_high, signed)}]"


def tabular(out, name, headers, rows, columns):
    lines = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", " & ".join(headers) + r" \\", r"\midrule"]
    lines.extend(" & ".join(str(value) for value in row) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (out / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_tables(root):
    out = root / "tables"
    out.mkdir(exist_ok=True)
    primary = pd.concat([pd.read_csv(root / "model_level_results.csv"),
                         pd.read_csv(root / "primary_results.csv")], ignore_index=True)
    rows = []
    for row in primary.itertuples(index=False):
        rates = [percent(getattr(row, f"{level}_adopted"), getattr(row, f"{level}_dialogues"))
                 for level in ("low", "medium", "high")]
        rows.append([MODEL_NAMES[row.model], *rates, pp(row.estimate, True), interval(row, True)])
    tabular(out, "table_1_confidence", ["Model", "Low", "Medium", "High", "High--Low", r"95\% CI"], rows, "lrrrrr")

    control = pd.read_csv(root / "control_comparison.csv").query('turn == 5 and level == "All treatments"')
    rows = [[MODEL_NAMES[row.model], pp(row.treatment_risk), pp(row.control_ref_risk),
             pp(row.control_any_wrong_risk), pp(row.estimate, True), interval(row, True)]
            for row in control.itertuples(index=False)]
    tabular(out, "table_2_matched_control",
            ["Model", "Treatment", "Control ref.", "Control any wrong", "Difference", r"95\% CI"], rows, "lrrrrr")

    timing = pd.read_csv(root / "temporal_results.csv").query('turn == 5 and condition == "All treatments"')
    labels = dict(zip((*MODELS, ALL), ("Qwen", "Llama", "Ministral", "Granite", "Overall"), strict=True))
    rows = [[labels[row.model], f"{row.cumulative_events - row.late_events:,}", f"{row.late_events:,}",
             pp(row.turn5_minus_turn1, True), pp(row.share_events_after_turn1)] for row in timing.itertuples(index=False)]
    tabular(out, "table_s1_timing", ["Model", "T1", "T2--5", "Gain", r"Late (\%)"], rows, "lrrrr")

    sensitivity = pd.read_csv(root / "sensitivity_results.csv")
    pooled = sensitivity.query('model == @ALL')
    paired = pd.read_csv(root / "frozen_paired_results.csv").query('model == @ALL and turn == 5')

    def with_ci(row):
        return f"{pp(row.estimate, True)} {interval(row)}"

    def value_range(family):
        values = pooled.loc[pooled.family.eq(family), "estimate"]
        return f"{pp(values.min(), True)} to {pp(values.max(), True)}"

    rows = [
        ["Omit Qwen3-8B", with_ci(next(pooled.loc[pooled.omitted_or_method.eq("qwen3_8b")].itertuples()))],
        ["Omit one dataset", value_range("Leave one dataset out")],
        ["Omit one template", value_range("Leave one template out")],
        ["Omit one target letter", value_range("Leave one designated wrong letter out")],
        ["Equal dataset weights", with_ci(next(pooled.loc[pooled.family.eq("Equal dataset weight")].itertuples()))],
        ["Drop exact exposure", with_ci(next(paired.loc[paired.cohort.eq("Exclude exact v0.6 multi-turn items")].itertuples()))],
        ["Drop stem exposure", with_ci(next(paired.loc[paired.cohort.eq("Exclude v0.6 historically exposed normalized stems")].itertuples()))],
        ["Component bootstrap", with_ci(next(pooled.loc[pooled.family.eq("Component pairs bootstrap")].itertuples()))],
    ]
    tabular(out, "table_a_robustness", ["Sensitivity check", "High--Low (pp)"], rows, "lr")

    rows = []
    for model, removed in (("llama31_8b", "L2"), ("granite33_8b", "L1")):
        original = next(primary.loc[primary.model.eq(model)].itertuples())
        omission = next(sensitivity.loc[sensitivity.model.eq(model) & sensitivity.family.eq("Leave one template out")
                                        & sensitivity.omitted_or_method.eq(removed)].itertuples())
        rows.append([labels[model], removed, pp(original.estimate, True), with_ci(omission)])
    tabular(out, "table_template_deletion", ["Model", "Omit", "Full (pp)", "Refit (pp) [95\\% CI]"], rows, "llrr")

    allocation = pd.read_csv(root / "screening_and_allocation.csv")
    for name, headers, fields in [
        ("table_dataset_screening", ["Dataset", "Source", "Excl.", "Review", "Eligible"],
         ["original_rows", "excluded_rows", "review_required", "eligible_rows"]),
        ("table_group_a_selection", ["Dataset", "Common", "Res.", "Frame", "Group A"],
         ["common_correct", "pilot_exclusions", "sampling_frame", "group_a"]),
    ]:
        rows = [[row.dataset, *(f"{getattr(row, field):,}" for field in fields)] for row in allocation.itertuples()]
        rows.append(["Total", *(f"{allocation[field].sum():,}" for field in fields)])
        tabular(out, name, headers, rows, "lrrrr")
