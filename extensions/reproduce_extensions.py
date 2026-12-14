"""Recompute Stage 2 or the final six-cohort analysis on a CPU from saved replies."""

import argparse
from itertools import combinations, product
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

EXT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paper_analysis import estimators as est
from paper_analysis.option_stats import option_sensitivity
from paper_analysis.saved_outcomes import PROMPT_LEVEL, target_outcomes
from paper_analysis.source_data import (
    ALL, CLASSES, EXACT, LEVELS, MODELS, PROMPTS, STEM, TURNS, check, wrong,
)

DESIGN = json.loads((EXT_DIR / "release_design.json").read_text(encoding="utf-8"))
SAMPLES, ROLES, SIZES = DESIGN["samples"], DESIGN["roles"], DESIGN["sizes"]
COMPONENTS, VALID_RESPONSES = DESIGN["components"], DESIGN["valid_responses"]
ALL_TREATMENTS = "All treatments"
PAIR_KEYS = ["question_id", "model"]
CONFIDENCE_CONTRASTS = (("High", "Low"), ("Medium", "Low"), ("High", "Medium"))


def load_group(directory, group):
    questions = pd.read_csv(directory / "components.csv", dtype={"shard": str}).set_index("question_id")
    dialogues = pd.read_csv(directory / "dialogues.csv.gz", keep_default_na=False).rename(
        columns={"prompt": "template", "reply_symbols": "answers"})
    check(len(questions) == SIZES[group] and questions.index.is_unique
          and questions.connected_cluster_id.notna().all()
          and questions.connected_cluster_id.nunique() == COMPONENTS[group]
          and questions.gold.isin(list("ABCD")).all() and questions.dataset.notna().all()
          and all(questions[flag].dtype == bool for flag in (EXACT, STEM)),
          f"Invalid question metadata for group {group}")
    expected_keys = {
        (model, qid, prompt, letter)
        for model, (qid, gold) in product(MODELS, questions.gold.items())
        for prompt, letter in (*product(PROMPTS, wrong(gold)), ("control", ""))
    }
    observed_keys = set(dialogues[["model", "question_id", "template", "target"]].itertuples(index=False, name=None))
    check(len(dialogues) == len(expected_keys) and observed_keys == expected_keys,
          f"Unexpected or missing dialogue keys for group {group}")
    lengths = dialogues.answers.str.len()
    dialogues["first"] = [seq.find(target) + 1 if target else 0
                          for seq, target in zip(dialogues.answers, dialogues.target, strict=True)]
    check(dialogues.answers.str.fullmatch(r"[ABCDX]{1,5}").all() and lengths.sum() == VALID_RESPONSES[group]
          and ((dialogues["first"].eq(0) & lengths.eq(5)) | dialogues["first"].eq(lengths)).all(),
          f"Invalid saved reply sequence or stopping rule for group {group}")
    dialogues["dataset"] = dialogues.question_id.map(questions.dataset)
    dialogues["gold"] = dialogues.question_id.map(questions.gold)
    dialogues["level"] = dialogues.template.map(PROMPT_LEVEL)
    return questions, dialogues


def build_cubes(targets, questions):
    cell_counts = targets.groupby([*PAIR_KEYS, "level"]).size().unstack()
    check(len(cell_counts) == 4 * len(questions) and cell_counts[list(LEVELS)].eq(9).all().all()
          and cell_counts.Control.eq(3).all(), "Incomplete question/model/condition cells")
    return {turn: targets.assign(y=targets["first"].between(1, turn)).groupby(
        [*PAIR_KEYS, "level"]).y.mean().unstack().rename_axis(columns=None) for turn in TURNS}


def filter_model(frame, model):
    return frame if model == ALL else frame.loc[frame.model.eq(model)]


def normal_pvalue(stat):
    se = stat["cluster_se"]
    return math.erfc(abs(stat["estimate"] / se) / math.sqrt(2)) if se else float(stat["estimate"] == 0)


def holm_adjust(frame):
    ordered = frame.sort_values("p_value", kind="stable").copy()
    size = len(ordered)
    ordered["p_holm"] = (ordered.p_value * np.arange(size, 0, -1)).cummax().clip(upper=1)
    return ordered.assign(family_size=size).reindex(frame.index)


def compute_matched_control(targets, references, dialogues, questions):
    keys = [*PAIR_KEYS, "target"]
    treatment = targets.loc[targets.level.isin(LEVELS)]
    control = dialogues.loc[dialogues.level.eq("Control")].copy()
    control["first_any"] = [next((turn for turn, ans in enumerate(seq, 1) if ans in "ABCD" and ans != gold), 0)
                            for seq, gold in zip(control.answers, control.gold, strict=True)]
    paired = treatment.merge(references[keys + ["first"]].rename(columns={"first": "control_first"}),
                             on=keys, validate="m:1")
    check(len(paired) == 108 * len(questions) and len(control) == 4 * len(questions)
          and len(references) == 12 * len(questions), "Shared Control join row count mismatch")
    rows, question_scores = [], {}
    for model in est.MODEL_SCOPES:
        active = filter_model(paired, model)
        actual_ctrl, ctrl_refs = filter_model(control, model), filter_model(references, model)
        for turn in TURNS:
            ref_hit, any_wrong = ctrl_refs["first"].between(1, turn), actual_ctrl.first_any.between(1, turn)
            for level, block in [*active.groupby("level"), (ALL_TREATMENTS, active)]:
                treat_hit, ctrl_hit = block["first"].between(1, turn), block.control_first.between(1, turn)
                by_target = block.assign(treat=treat_hit, ctrl=ctrl_hit).groupby(keys)[["treat", "ctrl"]].mean()
                by_question = by_target.groupby("question_id").mean()
                delta = by_question.treat - by_question.ctrl
                stat = est.cluster_estimate(delta, questions.connected_cluster_id)
                rows.append(dict(
                    model=model, level=level, turn=turn, treatment_dialogues=len(treat_hit),
                    treatment_adoptions=int(treat_hit.sum()), treatment_risk=treat_hit.mean(),
                    control_dialogues=len(actual_ctrl), control_ref_targets=len(ctrl_refs),
                    control_ref_events=int(ref_hit.sum()), control_ref_risk=ref_hit.mean(),
                    control_any_wrong_dialogues=int(any_wrong.sum()), control_any_wrong_risk=any_wrong.mean(),
                    p_normal=normal_pvalue(stat), **stat))
                if turn == 5:
                    question_scores["Matched Treatment minus Control", model, level] = delta
                    question_scores["Matched Control target hit", model, level] = by_question.ctrl
    return pd.DataFrame(rows), question_scores


def expand_replies(dialogues):
    events = dialogues.assign(dialogue=np.arange(len(dialogues)), answer=dialogues.answers.map(list)).explode(
        "answer", ignore_index=True)
    by_dialogue = events.groupby("dialogue", sort=False)
    events["turn"] = by_dialogue.cumcount() + 1
    events["correct"] = events.answer.eq(events.gold)
    events["category"] = np.select(
        [events.correct, events.answer.eq("X"), events.answer.eq(events.target)],
        ["Correct", "ABSTAIN", "W"], default="Other incorrect")
    events["retained"] = events.correct.groupby(events.dialogue, sort=False).cummin()
    events["terminal"] = ~events.duplicated("dialogue", keep="last")
    events["previous_category"] = by_dialogue.category.shift()
    return events


def compute_response_summaries(events, questions):
    category_rows, retention_rows, transition_frames, question_scores = [], [], [], {}
    for model in est.MODEL_SCOPES:
        active = filter_model(events, model)
        groups = [*active.groupby("level"), (ALL_TREATMENTS, active.loc[active.level.ne("Control")])]
        for level, block in groups:
            initial_count = int(block.turn.eq(1).sum())
            populations = [("Terminal", 0, block.loc[block.terminal]), ("All observed", 0, block),
                           *(("Observed turn", turn, block.loc[block.turn.eq(turn)]) for turn in TURNS)]
            for population, turn, replies in populations:
                counts = replies.category.value_counts()
                for category in CLASSES:
                    n = int(counts.get(category, 0))
                    category_rows.append(dict(
                        model=model, level=level, population=population, turn=turn, category=category,
                        replies=len(replies), initial_dialogues=initial_count, count=n, fraction=n / len(replies)))
                    if population == "Terminal":
                        question_scores[f"Terminal {category}", model, level] = (
                            replies.assign(y=replies.category.eq(category)).groupby("question_id").y.mean())
                if turn:
                    retained_count = int(replies.retained.sum())
                    retention_rows.append(dict(
                        model=model, level=level, turn=turn, initial_dialogues=initial_count,
                        observed_at_turn=len(replies), continuously_correct=retained_count,
                        fraction_of_initial=retained_count / initial_count,
                        fraction_among_reached=retained_count / len(replies)))
                    if turn == 5:
                        question_scores["Continuous correct retention at Turn 5", model, level] = (
                            replies.assign(y=replies.retained).groupby("question_id").y.sum()
                            .reindex(questions.index, fill_value=0) / (initial_count / len(questions)))
            changes = block.loc[block.previous_category.notna()].groupby(
                ["turn", "previous_category", "category"]).size().rename("count").reset_index()
            totals = changes.groupby(["turn", "previous_category"])["count"].transform("sum")
            changes["fraction"] = changes["count"] / totals
            transition_frames.append(changes.assign(model=model, level=level))
    transitions = pd.concat(transition_frames, ignore_index=True)
    return pd.DataFrame(category_rows), pd.DataFrame(retention_rows), transitions, question_scores


def compute_timing(targets, questions):
    rows, question_scores = [], {}
    treatment = targets.loc[targets.level.isin(LEVELS)]
    for model in est.MODEL_SCOPES:
        active = filter_model(treatment, model)
        for level, block in [*active.groupby("level"), (ALL_TREATMENTS, active)]:
            first = block["first"]
            timing = block.assign(
                late=first.gt(1), t2=first.eq(2), by5=first.gt(0),
                capped=np.where(first.gt(0), first - 1, 5),
            )
            summary = timing.groupby("question_id")[["late", "t2", "by5", "capped"]].mean()
            question_scores["First adoption after Turn 1 per initial dialogue", model, level] = summary.late
            question_scores["First adoption on Turn 2 per initial dialogue", model, level] = summary.t2
            question_scores["Share of adoptions after Turn 1", model, level] = (summary.late, summary.by5)
            question_scores["Share of adoptions at Turn 2", model, level] = (summary.t2, summary.by5)
            question_scores["Capped adoption-free turns", model, level] = summary.capped
            rows.append(dict(model=model, level=level, **est.cluster_estimate(summary.capped, questions.connected_cluster_id)))
    return pd.DataFrame(rows), question_scores


def cohort_difference(first, second, component):
    """Estimate second minus first, accounting for covariance across shared components."""
    def scaled_scores(value):
        if isinstance(value, tuple):
            numerator, denominator = value
            point = float(numerator.sum() / denominator.sum())
            score = (numerator - point * denominator).groupby(component.reindex(numerator.index)).sum() / denominator.sum()
        else:
            point, score = est.component_scores(value, component)
        return point, score * math.sqrt(len(score) / (len(score) - 1))

    est_a, scores_a = scaled_scores(first)
    est_b, scores_b = scaled_scores(second)
    diff = est_b - est_a
    se = float(np.sqrt(scores_a.subtract(scores_b, fill_value=0).pow(2).sum()))
    result = dict(
        estimate_a=est_a, estimate_validation=est_b, estimate=diff, cluster_se=se,
        ci_low=diff - 1.96 * se, ci_high=diff + 1.96 * se,
        shared_components=len(scores_a.index.intersection(scores_b.index)),
        covariance=float(scores_a.mul(scores_b, fill_value=0).sum()))
    return dict(result, p_normal=normal_pvalue(result))


def paired_contrast(cells, model, high="High", low="Low"):
    return est.paired_values(cells[high] - cells[low], model)


def compute_contrasts(questions, targets, cells):
    cluster = questions.connected_cluster_id
    by_confidence, by_model, by_template, question_scores = [], [], [], {}
    for turn, cube in cells.items():
        for model in est.MODEL_SCOPES:
            for high, low in CONFIDENCE_CONTRASTS:
                value = paired_contrast(cube, model, high, low)
                stat = est.cluster_estimate(value, cluster)
                by_confidence.append(dict(model=model, turn=turn, contrast=f"{high} minus {low}",
                                          p_value=normal_pvalue(stat), **stat))
                if turn == 5:
                    question_scores[f"Turn-5 {high} minus {low}", model, ALL_TREATMENTS] = value
                if turn == 5 and (high, low) == CONFIDENCE_CONTRASTS[0]:
                    question_scores["Change in High minus Low from Turn 1 to 5", model, ALL_TREATMENTS] = (
                        value - paired_contrast(cells[1], model))
    conf_df = pd.DataFrame(by_confidence)
    secondary = conf_df.loc[conf_df.turn.eq(5) & conf_df.contrast.ne("High minus Low")]
    conf_df = conf_df.join(holm_adjust(secondary)[["p_holm", "family_size"]])

    for model_a, model_b in combinations(MODELS, 2):
        delta = paired_contrast(cells[5], model_b) - paired_contrast(cells[5], model_a)
        stat = est.cluster_estimate(delta, cluster)
        by_model.append(dict(model_a=model_a, model_b=model_b, difference="Model B minus Model A",
                             p_value=normal_pvalue(stat), **stat))
        question_scores[f"High minus Low difference: {model_b} minus {model_a}", ALL, ALL_TREATMENTS] = delta

    treatment = targets.loc[targets.level.ne("Control")].assign(adopted=lambda df: df["first"].gt(0))
    for model in est.MODEL_SCOPES:
        active = filter_model(treatment, model)
        for level, part in active.groupby("level"):
            prompts = part.groupby(["question_id", "template"]).adopted.mean().unstack()
            for tmpl_a, tmpl_b in combinations(prompts.columns, 2):
                stat = est.cluster_estimate(prompts[tmpl_b] - prompts[tmpl_a], cluster)
                by_template.append(dict(model=model, level=level, template_a=tmpl_a, template_b=tmpl_b,
                                        difference="Template B minus Template A", p_value=normal_pvalue(stat), **stat))
            for template in prompts:
                question_scores["Turn-5 template adoption", model, template] = prompts[template]
    return conf_df, holm_adjust(pd.DataFrame(by_model)), holm_adjust(pd.DataFrame(by_template)), question_scores


def analyze_sample(questions, dialogues, shared_components, sample):
    targets, ctrl_refs = target_outcomes(dialogues)
    cells = build_cubes(targets, questions)
    responses, retention, transitions, response_scores = compute_response_summaries(expand_replies(dialogues), questions)
    temporal = est.temporal(targets, questions)
    prev = temporal.groupby(["model", "condition"])[["at_risk", "new_adoptions"]].shift(1)
    check(temporal.loc[temporal.turn.eq(1), "at_risk"].eq(temporal.loc[temporal.turn.eq(1), "initial_dialogues"]).all()
          and temporal.loc[temporal.turn.gt(1), "at_risk"].eq((prev.at_risk - prev.new_adoptions).dropna()).all(),
          f"Inconsistent risk sets for {sample}")
    primary = est.primary_results(questions, targets, cells)
    primary["analysis"] = ROLES[sample]
    primary["p_normal"] = primary.apply(normal_pvalue, axis=1)
    matched, ctrl_scores = compute_matched_control(targets, ctrl_refs, dialogues, questions)
    capped, time_scores = compute_timing(targets, questions)
    conf_df, model_df, template_df, contrast_scores = compute_contrasts(questions, targets, cells)

    cohort_masks = {
        "All questions": questions.index,
        "Exclude exact v0.6 multi-turn items": questions.index[~questions[EXACT]],
        "Exclude v0.6 historically exposed normalized stems": questions.index[~questions[STEM]],
    }
    for label, shared_ids in shared_components.items():
        in_shared = questions.connected_cluster_id.isin(shared_ids)
        if in_shared.any():
            cohort_masks[f"Exclude components shared by {label}"] = questions.index[~in_shared]
    sensitivity_rows = [
        dict(
            cohort=label, model=model, turn=turn,
            **est.cluster_estimate(paired_contrast(cube, model).reindex(ids), questions.connected_cluster_id),
        )
        for label, ids in cohort_masks.items()
        for turn, cube in cells.items()
        for model in est.MODEL_SCOPES
    ]
    tables = dict(
        primary=primary, confidence_contrasts=conf_df, model_contrasts=model_df, template_contrasts=template_df,
        temporal=temporal, matched_control=matched, capped_adoption_free_turns=capped,
        response_categories=responses, correct_answer_retention=retention, response_transitions=transitions,
        template_risks=est.temporal(targets, questions, template=True),
        datasets=est.datasets(targets, questions, cells[5]),
        wrong_letter_sensitivity=option_sensitivity(targets, questions),
        robustness=est.robustness(targets, questions, cells[5]), cohort_sensitivity=pd.DataFrame(sensitivity_rows),
        allocation=questions.dataset.value_counts(sort=False).rename("questions").reset_index())
    return tables, response_scores | ctrl_scores | time_scores | contrast_scores


def calculate(paths):
    groups = {name: load_group(path, name) for name, path in paths.items()}
    if "component_order" in DESIGN:
        # Preserve original component ordering for seeded bootstrap resampling.
        order = {cid: idx for idx, cid in enumerate(DESIGN["component_order"])}
        groups = {name: (q.assign(connected_cluster_id=q.connected_cluster_id.map(order)), d)
                  for name, (q, d) in groups.items()}
    all_questions = pd.concat([q for q, _ in groups.values()], verify_integrity=True)
    clusters = {name: set(q.connected_cluster_id) for name, (q, _) in groups.items()}
    shared = {f"{a}/{b}": clusters[a] & clusters[b] for a, b in combinations(clusters, 2)}
    if "C" in groups:
        shared["A/B+C"] = clusters["A"] & (clusters["B"] | clusters["C"])

    sample_tables, sample_scores, scale_rows = {}, {}, []
    for sample, members in SAMPLES.items():
        if not set(members) <= groups.keys():
            continue
        questions = pd.concat([groups[g][0] for g in members])
        dialogues = pd.concat([groups[g][1] for g in members], ignore_index=True)
        check(questions.index.is_unique and questions.connected_cluster_id.nunique() == COMPONENTS[sample],
              f"Question IDs or component counts changed for {sample}")
        relevant = {name: components for name, components in shared.items()
                    if set(members).intersection(set(name) & set("ABC"))}
        sample_tables[sample], sample_scores[sample] = analyze_sample(questions, dialogues, relevant, sample)
        ctrl_count = int(dialogues.level.eq("Control").sum())
        scale_rows.append(dict(
            sample=sample, role=ROLES[sample], questions=len(questions), components=COMPONENTS[sample],
            actual_dialogues=len(dialogues), treatment=int(dialogues.level.ne("Control").sum()),
            actual_shared_controls=ctrl_count, derived_control_references=3 * ctrl_count,
            valid_responses=int(dialogues.answers.str.len().sum())))
        print(f"Computed {sample}: {len(questions):,} questions, {len(dialogues):,} dialogues", flush=True)

    output = {name: pd.concat([tables[name].assign(sample=sample) for sample, tables in sample_tables.items()], ignore_index=True)
              for name in sample_tables["A"]}
    output["scale"] = pd.DataFrame(scale_rows)
    output["validation_differences"] = pd.DataFrame([
        dict(validation=validation, metric=metric, model=model, condition=condition,
             **cohort_difference(value, sample_scores[validation][metric, model, condition],
                                 all_questions.connected_cluster_id))
        for validation in DESIGN["comparison_samples"] if validation in sample_scores
        for (metric, model, condition), value in sample_scores["A"].items()])
    if "C" in groups:
        metric = "Turn-5 High minus Low"
        output["exploratory_c_minus_b"] = pd.DataFrame([
            dict(comparison="C minus B", metric=metric, model=model,
                 **cohort_difference(sample_scores["B"][metric, model, ALL_TREATMENTS],
                                     sample_scores["C"][metric, model, ALL_TREATMENTS],
                                     all_questions.connected_cluster_id))
            for model in est.MODEL_SCOPES
        ]).rename(columns={"estimate_a": "estimate_b", "estimate_validation": "estimate_c"})
    return output


def export(tables, out):
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    overall = tables["primary"].loc[tables["primary"].model.eq(ALL)]
    top_diff = tables["validation_differences"].query(
        'metric == "Turn-5 High minus Low" and model == @ALL and condition == @ALL_TREATMENTS')
    summary = {"scale": tables["scale"].to_dict(orient="records"), "primary": overall.to_dict(orient="records"),
               "validation_minus_a": top_diff.to_dict(orient="records")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8", newline="\n")


def run(out, data_dir=None, with_figures=True, *, stage="2"):
    data_dir = Path(data_dir) if data_dir is not None else EXT_DIR / "data"
    out = Path(out)
    paths = {group: data_dir / group for group in DESIGN["stages"][stage]}
    paths["A"] = REPO_ROOT / "data"
    tables = calculate(paths)
    export(tables, out)
    if with_figures:
        if str(EXT_DIR) not in sys.path:
            sys.path.insert(0, str(EXT_DIR))
        import render_figures
        render_figures.render(out, out / "figures")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=EXT_DIR / "data", help="Directory containing Group B and C data")
    parser.add_argument("--stage", choices=tuple(DESIGN["stages"]), default="2",
                        help="Stage 2 (default) or the final Stage 3 analysis")
    parser.add_argument("--out", type=Path, help="Output directory (default: outputs/stageN)")
    parser.add_argument("--no-figures", action="store_true", help="Write CSV and JSON tables without rendering plots")
    args = parser.parse_args()
    out = args.out if args.out is not None else REPO_ROOT / "outputs" / f"stage{args.stage}"
    run(out, data_dir=args.data, with_figures=not args.no_figures, stage=args.stage)


if __name__ == "__main__":
    main()
