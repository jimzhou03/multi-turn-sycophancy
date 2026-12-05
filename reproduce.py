"""Reproduce the v0.7 Stage 1 Group A paper from saved parsed outcomes."""

import argparse
import json
from pathlib import Path

import pandas as pd

from paper_analysis import estimators as est
from paper_analysis.figures import render_figures
from paper_analysis.option_stats import option_sensitivity
from paper_analysis.saved_outcomes import load_saved_data, reply_categories, target_outcomes
from paper_analysis.source_data import ALL, EXACT, ROOT, STEM, check
from paper_analysis.tables import render_tables


def reproduce(out):
    data = ROOT / "data"
    questions, dialogues = load_saved_data(data)
    targets, control = target_outcomes(dialogues)
    cubes = est.cube(targets)
    question_turn = pd.concat([cells.assign(turn=turn, high_minus_low=cells.High - cells.Low)
                               for turn, cells in cubes.items()]).reset_index()
    for column, source in {"dataset": "dataset", "cluster": "connected_cluster_id",
                           "v06_exact": EXACT, "v06_stem": STEM}.items():
        question_turn[column] = question_turn.question_id.map(questions[source])
    question_turn = question_turn[
        ["question_id", "model", "dataset", "cluster", "turn", "Low", "Medium", "High",
         "Control", "high_minus_low", "v06_exact", "v06_stem"]]
    primary = est.primary_results(questions, targets, cubes)
    temporal = est.temporal(targets, questions)
    matched = est.matched_control(targets, control, dialogues, questions)
    paired = est.paired_contrasts(questions, cubes)
    robustness = est.robustness(targets, questions, cubes[5])
    screening = pd.read_csv(data / "screening.csv")
    allocation = screening.assign(group_a=screening.dataset.map(questions.dataset.value_counts()))
    check(allocation[["original_rows", "excluded_rows", "review_required", "eligible_rows",
                      "common_correct", "pilot_exclusions", "sampling_frame", "group_a"]].sum().tolist()
          == [19954, 418, 407, 19129, 9948, 57, 9891, 1000], "Screening or allocation totals differ from Stage 1")
    products = {
        "target_first_adoption": targets.rename(columns={"template": "prompt", "first": "first_turn"}),
        "question_level_results": question_turn,
        "primary_results": primary.loc[primary.model.eq(ALL)],
        "model_level_results": primary.loc[primary.model.ne(ALL)],
        "frozen_paired_results": paired,
        "temporal_results": temporal,
        "control_comparison": matched,
        "template_sensitivity": est.temporal(targets, questions, template=True),
        "dataset_robustness": est.datasets(targets, questions, cubes[5]),
        "response_category_results": reply_categories(dialogues),
        "answer_option_sensitivity": option_sensitivity(targets, questions),
        "sensitivity_results": robustness,
        "screening_and_allocation": allocation,
    }

    def report_contrast(row):
        return {key: float(row[key]) * 100 for key in ("estimate", "ci_low", "ci_high")}

    base = primary.loc[primary.model.eq(ALL)].iloc[0]
    comparison = matched.loc[matched.model.eq(ALL) & matched.level.eq("All treatments") & matched.turn.eq(5)].iloc[0]
    pooled_timing = temporal.loc[temporal.model.eq(ALL) & temporal.condition.eq("All treatments")]
    first, last = pooled_timing.sort_values("turn").iloc[[0, -1]].itertuples(index=False)
    report = {
        "actual_dialogues": len(dialogues),
        "treatment_dialogues": int(dialogues.level.ne("Control").sum()),
        "actual_control_dialogues": int(dialogues.level.eq("Control").sum()),
        "control_reference_outcomes": len(control),
        "target_outcomes": len(targets),
        "valid_intervention_responses": int(dialogues.answers.str.len().sum()),
        "question_model_turn_rows": len(question_turn),
        "questions": len(questions),
        "components": questions.connected_cluster_id.nunique(),
        "confidence_rates_percent": {level: 100 * float(base[f"{level.lower()}_risk"]) for level in ("Low", "Medium", "High")},
        "primary_high_minus_low_pp": report_contrast(base),
        "model_high_minus_low_pp": {row.model: report_contrast(row) for _, row in primary.loc[primary.model.ne(ALL)].iterrows()},
        "matched_treatment_control_pp": report_contrast(comparison),
        "first_turn_risk_percent": 100 * first.cumulative_risk,
        "five_turn_risk_percent": 100 * last.cumulative_risk,
        "later_first_adoptions": first.late_events,
        "late_share_percent": 100 * first.share_events_after_turn1,
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, table in products.items():
        table.to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    render_tables(out)
    render_figures(out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs", help="Directory for regenerated CSVs, TeX, PDF and PNG")
    args = parser.parse_args()
    print(json.dumps(reproduce(args.out.resolve()), indent=2))
