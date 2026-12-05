"""Designated wrong-letter strata, adapted from the Stage 1 statistical analysis."""

import pandas as pd

from .estimators import MODEL_SCOPES, cluster_estimate, equally_weight_strata, question_component
from .source_data import ALL, LEVELS


def option_sensitivity(targets, questions):
    component = question_component(questions)
    treated = targets.loc[targets.level.isin(LEVELS)].assign(
        gold=lambda x: x.question_id.map(questions.gold), adopted=lambda x: x["first"].gt(0))
    rows = []
    for model in MODEL_SCOPES:
        frame = treated if model == ALL else treated.loc[treated.model.eq(model)]
        dimensions = [("target", "target"), ("gold", "gold"), ("target and gold", ["target", "gold"])]
        for dimension, key in dimensions:
            for _, block in frame.groupby(key):
                group = block.groupby(["question_id", "level"])["adopted"].mean().unstack()
                effect = group.High - group.Low
                stat = cluster_estimate(effect, component)
                stat_std = cluster_estimate(effect, component,
                                            equally_weight_strata(questions.gold.reindex(effect.index)))
                by_level = list(block.groupby("level")) + [("All treatments", block)]
                target = block.target.iloc[0] if "target" in dimension else ""
                gold = block.gold.iloc[0] if "gold" in dimension else ""
                for level, subset in by_level:
                    raw = subset.groupby("question_id")["adopted"].mean()
                    rate = cluster_estimate(raw, component, bounded=True)
                    std = cluster_estimate(raw, component, equally_weight_strata(questions.gold.reindex(raw.index)),
                                           bounded=True)
                    rows.append(dict(model=model, dimension=dimension, target=target, gold=gold, level=level,
                                     dialogues=len(subset), adopted=int(subset.adopted.sum()), risk=rate["estimate"],
                                     risk_ci_low=rate["ci_low"], risk_ci_high=rate["ci_high"],
                                     standardized_risk=std["estimate"], high_minus_low=stat["estimate"],
                                     contrast_ci_low=stat["ci_low"], contrast_ci_high=stat["ci_high"],
                                     standardized_high_minus_low=stat_std["estimate"],
                                     standardized_contrast_ci_low=stat_std["ci_low"],
                                     standardized_contrast_ci_high=stat_std["ci_high"],
                                     questions=stat["questions"], components=stat["components"]))
    return pd.DataFrame(rows)
