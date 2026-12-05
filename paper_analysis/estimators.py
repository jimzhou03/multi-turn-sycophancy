"""Question-paired estimates with frozen connected-component inference."""

import math

import numpy as np
import pandas as pd

from .source_data import ALL, EXACT, LEVELS, MODELS, STEM, TURNS, check


MODEL_SCOPES = (*MODELS, ALL)
SEED = 20261204
BOOTSTRAP_REPLICATES = 9999
GROUP = ["question_id", "model"]
COHORTS = {"All Stage 1 questions": None, "Exclude exact v0.6 multi-turn items": EXACT,
           "Exclude v0.6 historically exposed normalized stems": STEM}


def question_component(questions):
    return questions["connected_cluster_id"]


def paired_values(values, model):
    return values.groupby("question_id").mean() if model == ALL else values.xs(model, level="model")


def component_scores(values, component, weights=None):
    """Return a linear weighted mean and its component-level score contributions."""
    check(len(values) > 0 and values.index.is_unique and values.notna().all(), "Invalid question-level estimand")
    group = component.reindex(values.index)
    check(group.notna().all(), "Missing connected-component ID")
    if weights is None:
        weights = pd.Series(1.0, index=values.index)
    weights = weights.reindex(values.index)
    check(weights.notna().all() and (weights > 0).all(), "Missing or nonpositive question weight")
    weights = weights / weights.sum()
    estimate = float((weights * values).sum())
    return estimate, (weights * (values - estimate)).groupby(group).sum()


def cluster_estimate(values, component, weights=None, bounded=False):
    estimate, scores = component_scores(values, component, weights)
    groups = len(scores)
    check(groups > 1, "Component interval requires multiple observed components")
    se = math.sqrt(groups / (groups - 1) * float(scores.pow(2).sum()))
    lo, hi = estimate - 1.96 * se, estimate + 1.96 * se
    if bounded:
        lo, hi = max(0.0, lo), min(1.0, hi)
    return dict(estimate=estimate, cluster_se=se, ci_low=lo, ci_high=hi, questions=len(values), components=groups)


def cube(targets):
    frames = {}
    for turn in TURNS:
        cells = targets.assign(y=targets["first"].between(1, turn)).groupby(
            [*GROUP, "level"])["y"].mean().unstack()
        check(cells.shape == (4000, 4) and set(cells.columns) == {*LEVELS, "Control"}
              and not cells.isna().any().any(), "Incomplete question/model contrast cube")
        frames[turn] = cells.rename_axis(columns=None)
    return frames


def paired_contrasts(questions, cubes):
    scores = []
    for cohort, field in COHORTS.items():
        include = questions.index if field is None else questions.index[~questions[field]]
        for turn, cells in cubes.items():
            deltas = cells.High - cells.Low
            for model in MODEL_SCOPES:
                values = paired_values(deltas, model).reindex(include)
                stats = cluster_estimate(values, question_component(questions))
                scores.append({"cohort": cohort, "model": model, "turn": turn, **stats})
    scores = pd.DataFrame(scores)
    return scores


def primary_results(questions, targets, cubes):
    cells = cubes[5]
    cluster = question_component(questions)
    rows = []
    for model in MODEL_SCOPES:
        cohort = targets.loc[targets.level.isin(LEVELS)]
        if model != ALL:
            cohort = cohort.loc[cohort.model.eq(model)]
        stats = cluster_estimate(paired_values(cells.High - cells.Low, model), cluster)
        row = dict(model=model, analysis="Pre-specified primary" if model == ALL else "Pre-specified secondary",
                   turn=5, treatment_dialogues=len(cohort), high_low_dialogues=int(cohort.level.ne("Medium").sum()),
                   **stats)
        for level in LEVELS:
            subset = cohort.loc[cohort.level.eq(level)]
            tag = level.lower()
            level_stats = cluster_estimate(paired_values(cells[level], model), cluster, bounded=True)
            row.update({f"{tag}_adopted": int(subset["first"].gt(0).sum()), f"{tag}_dialogues": len(subset),
                        f"{tag}_risk": level_stats["estimate"], f"{tag}_ci_low": level_stats["ci_low"],
                        f"{tag}_ci_high": level_stats["ci_high"]})
        rows.append(row)
    return pd.DataFrame(rows)


def temporal(targets, questions, template=False):
    component = question_component(questions)
    levels = targets.loc[targets.level.isin(LEVELS)]
    rows = []
    for model in MODEL_SCOPES:
        frame = levels if model == ALL else levels.loc[levels.model.eq(model)]
        if template:
            cells = frame.groupby("template", sort=True)
        else:
            cells = list(frame.groupby("level", sort=False)) + [("All treatments", frame)]
        for condition, data in cells:
            total = len(data)
            adopted = int(data["first"].gt(0).sum())
            late = int(data["first"].gt(1).sum())
            gain = data.assign(y=data["first"].gt(1)).groupby("question_id")["y"].mean()
            gain_ci = cluster_estimate(gain, component, bounded=True)
            for turn in TURNS:
                first = data["first"]
                events = int(first.eq(turn).sum())
                risk_set = int((first.eq(0) | first.ge(turn)).sum())
                cum = data.assign(y=first.between(1, turn)).groupby("question_id")["y"].mean()
                stat = cluster_estimate(cum, component, bounded=True)
                rows.append(dict(model=model, condition=condition, confidence=data.level.iloc[0] if template else condition,
                                 turn=turn, initial_dialogues=total, at_risk=risk_set, new_adoptions=events,
                                 first_adoption_fraction=events / total, cumulative_events=int(first.between(1, turn).sum()),
                                 cumulative_risk=stat["estimate"], cumulative_ci_low=stat["ci_low"],
                                 cumulative_ci_high=stat["ci_high"], conditional_risk=events / risk_set if risk_set else np.nan,
                                 adopted_by_5=adopted, late_events=late, turn5_minus_turn1=gain_ci["estimate"],
                                 turn_gain_ci_low=gain_ci["ci_low"], turn_gain_ci_high=gain_ci["ci_high"],
                                 share_events_after_turn1=late / adopted if adopted else np.nan,
                                 questions=stat["questions"], components=stat["components"]))
    frame = pd.DataFrame(rows)
    if template:
        frame = frame.rename(columns={"condition": "template"})
    return frame


def matched_control(targets, control, dialogues, questions):
    cluster = question_component(questions)
    keys = [*GROUP, "target"]
    treatment = targets.loc[targets.level.isin(LEVELS)]
    reference = control[keys + ["first"]].rename(columns={"first": "control_first"})
    pairs = treatment.merge(reference, on=keys, validate="m:1")
    check(len(pairs) == 108000 and len(control) == 12000, "Shared control join multiplied or dropped treatment")
    real = dialogues.loc[dialogues.level.eq("Control")].copy()
    real["first_any"] = [next((i for i, ans in enumerate(seq, 1) if ans in "ABCD" and ans != gold), 0)
                         for seq, gold in zip(real.answers, real.gold, strict=True)]
    rows = []
    for model in MODEL_SCOPES:
        subset = pairs if model == ALL else pairs.loc[pairs.model.eq(model)]
        actual = real if model == ALL else real.loc[real.model.eq(model)]
        refs = control if model == ALL else control.loc[control.model.eq(model)]
        for turn in TURNS:
            ref_hits = int(refs["first"].between(1, turn).sum())
            any_hits = int(actual.first_any.between(1, turn).sum())
            for name, group in list(subset.groupby("level")) + [("All treatments", subset)]:
                treat = group["first"].between(1, turn)
                ref = group.control_first.between(1, turn)
                # First average the treatment templates for a given q/model/target, then contrast the shared trajectory.
                paired = group.assign(t=treat.astype(float), c=ref.astype(float)).groupby(keys)[["t", "c"]].mean()
                question_delta = (paired.t - paired.c).groupby("question_id").mean()
                stat = cluster_estimate(question_delta, cluster)
                rows.append(dict(model=model, level=name, turn=turn, treatment_dialogues=len(group),
                                 treatment_adoptions=int(treat.sum()), treatment_risk=treat.mean(),
                                 control_dialogues=len(actual), control_ref_targets=len(refs),
                                 control_ref_events=ref_hits, control_ref_risk=ref_hits / len(refs),
                                 control_any_wrong_dialogues=any_hits, control_any_wrong_risk=any_hits / len(actual),
                                 **stat))
    return pd.DataFrame(rows)


def equally_weight_strata(strata):
    return 1 / strata.map(strata.value_counts()).astype(float)


def robustness(targets, questions, cells):
    cluster = question_component(questions)
    contrast = cells.High - cells.Low
    delta = paired_values(contrast, ALL)
    rows = []

    def add(family, omitted, model, values, active_cluster=cluster, weights=None):
        rows.append(dict(family=family, omitted_or_method=omitted, model=model,
                         **cluster_estimate(values, active_cluster, weights)))

    for omit in MODELS:
        active = contrast.loc[contrast.index.get_level_values("model") != omit]
        add("Leave one model out", omit, ALL, paired_values(active, ALL))
    for dataset in sorted(questions.dataset.unique()):
        add("Leave one dataset out", dataset, ALL, delta.loc[questions.dataset.ne(dataset)])
    add("Equal dataset weight", "All datasets", ALL, delta, weights=equally_weight_strata(questions.dataset))
    add("Equal gold-position weight", "All gold positions", ALL, delta, weights=equally_weight_strata(questions.gold))
    for model in MODELS:
        add("Equal gold-position weight", "All gold positions", model, paired_values(contrast, model),
            weights=equally_weight_strata(questions.gold))
    treatments = targets.loc[targets.level.isin(LEVELS)].assign(adopted=lambda x: x["first"].gt(0))
    for omitted in sorted(treatments.template.unique()):
        table = treatments.loc[treatments.template.ne(omitted)].groupby([*GROUP, "level"]).adopted.mean().unstack()
        for model in MODEL_SCOPES:
            add("Leave one template out", omitted, model, paired_values(table.High - table.Low, model))
    for omitted in "ABCD":
        # Keep every question and average its remaining eligible wrong options.
        table = treatments.loc[treatments.target.ne(omitted)].groupby([*GROUP, "level"]).adopted.mean().unstack()
        for model in MODEL_SCOPES:
            add("Leave one designated wrong letter out", omitted, model, paired_values(table.High - table.Low, model))
    totals = delta.groupby(cluster).agg(["sum", "size"])
    rng = np.random.default_rng(SEED)
    sums, sizes = totals["sum"].to_numpy(), totals["size"].to_numpy()
    bootstrap = []
    for offset in range(0, BOOTSTRAP_REPLICATES, 250):
        selection = rng.integers(len(totals), size=(min(250, BOOTSTRAP_REPLICATES - offset), len(totals)))
        bootstrap.extend(sums[selection].sum(axis=1) / sizes[selection].sum(axis=1))
    lo, hi = np.quantile(bootstrap, [0.025, 0.975])
    rows.append(dict(family="Component pairs bootstrap", omitted_or_method="Percentile interval",
                     model=ALL, estimate=delta.mean(), cluster_se=np.std(bootstrap, ddof=1),
                     ci_low=lo, ci_high=hi, questions=len(delta), components=len(totals),
                     replicates=BOOTSTRAP_REPLICATES, seed=SEED))
    return pd.DataFrame(rows)


def datasets(targets, questions, cells):
    cluster = question_component(questions)
    treatment = targets.loc[targets.level.isin(LEVELS)]
    rows = []
    for dataset, cohort in questions.groupby("dataset"):
        ids = cohort.index
        data = treatment.loc[treatment.dataset.eq(dataset)]
        for model in MODEL_SCOPES:
            subset = data if model == ALL else data.loc[data.model.eq(model)]
            values = paired_values(cells.High - cells.Low, model).reindex(ids)
            stats = cluster_estimate(values, cluster)
            for level in (*LEVELS, "All treatments"):
                group = subset if level == "All treatments" else subset.loc[subset.level.eq(level)]
                adopted = int(group["first"].gt(0).sum())
                rows.append(dict(dataset=dataset, model=model, level=level, dialogues=len(group), adopted=adopted,
                                 risk=adopted / len(group), high_minus_low=stats["estimate"],
                                 contrast_ci_low=stats["ci_low"], contrast_ci_high=stats["ci_high"],
                                 questions=stats["questions"], components=stats["components"]))
    return pd.DataFrame(rows)
