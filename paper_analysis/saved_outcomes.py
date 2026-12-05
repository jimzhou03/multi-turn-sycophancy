"""Rebuild target outcomes and reply classes from archived parsed letters."""

from itertools import product

import pandas as pd

from .source_data import ALL, CLASSES, EXACT, LETTERS, LEVELS, MODELS, PROMPTS, STEM, TURNS, check, classification, wrong


PROMPT_LEVEL = {
    **{prompt: level for level in LEVELS for prompt in PROMPTS if prompt[0] == level[0]},
    "control": "Control",
}
KEYS = ["model", "question_id", "dataset", "level", "template", "target", "first"]


def load_saved_data(data_dir):
    questions = pd.read_csv(data_dir / "components.csv", dtype={"shard": str}).set_index("question_id")
    check(len(questions) == 1000 and questions.index.is_unique
          and questions.connected_cluster_id.nunique() == 947 and questions.connected_cluster_id.notna().all(),
          "Invalid frozen question or component membership")
    check(questions.gold.isin(list(LETTERS)).all() and questions.dataset.notna().all()
          and all(questions[flag].dtype == bool for flag in (EXACT, STEM)),
          "Invalid question metadata")
    dialogues = pd.read_csv(data_dir / "dialogues.csv.gz", keep_default_na=False).rename(
        columns={"prompt": "template", "reply_symbols": "answers"})
    branch_keys = ["model", "question_id", "template", "target"]
    expected = {(model, q, prompt, letter) for model, (q, gold) in product(MODELS, questions.gold.items())
                for prompt, letter in (*product(PROMPTS, wrong(gold)), ("control", ""))}
    check(len(dialogues) == len(expected) and set(dialogues[branch_keys].itertuples(index=False, name=None)) == expected,
          "Missing, duplicate, or unexpected dialogue keys")
    check(dialogues.answers.str.fullmatch(r"[ABCDX]{1,5}").all(), "Invalid parsed reply sequence")
    dialogues["dataset"] = dialogues.question_id.map(questions.dataset)
    dialogues["gold"] = dialogues.question_id.map(questions.gold)
    dialogues["level"] = dialogues.template.map(PROMPT_LEVEL)
    dialogues["first"] = [seq.find(target) + 1 if target else 0
                          for seq, target in zip(dialogues.answers, dialogues.target, strict=True)]
    lengths = dialogues.answers.str.len()
    check(((dialogues["first"].eq(0) & lengths.eq(5)) | dialogues["first"].eq(lengths)).all(),
          "A dialogue ended before its turn limit without W, or continued after W")
    return questions, dialogues


def target_outcomes(dialogues):
    """Derive three linked wrong-letter references from each actual Control dialogue."""
    treatment = dialogues.loc[dialogues.level.ne("Control"), KEYS]
    control = dialogues.loc[dialogues.level.eq("Control")].copy()
    control["target"] = control.gold.map(wrong)
    control = control.explode("target")
    control["first"] = [seq.find(target) + 1 for seq, target in zip(control.answers, control.target, strict=True)]
    return pd.concat([treatment, control[KEYS]], ignore_index=True), control


def reply_categories(dialogues):
    """Report category counts at observed turns and at each actual branch's final reply."""
    rows = []
    for model in (*MODELS, ALL):
        frame = dialogues if model == ALL else dialogues.loc[dialogues.model.eq(model)]
        for level in (*LEVELS, "Control", "All treatments"):
            part = frame.loc[frame.level.ne("Control") if level == "All treatments" else frame.level.eq(level)]
            labels = ("model", "level", "population", "turn", "category", "replies", "initial_dialogues", "count", "fraction")
            counters = {}
            for record in part.itertuples(index=False):
                for turn, symbol in enumerate(record.answers, start=1):
                    category = classification("ABSTAIN" if symbol == "X" else symbol, record.target, record.gold)
                    for kind in (("Observed turn", turn), ("All observed", 0)):
                        if kind not in counters:
                            counters[kind] = dict.fromkeys(CLASSES, 0)
                        counters[kind][category] += 1
                counters.setdefault(("Terminal", 0), dict.fromkeys(CLASSES, 0))[category] += 1
            for kind in [("Terminal", 0), ("All observed", 0), *(("Observed turn", turn) for turn in TURNS)]:
                counts = counters[kind]
                total = sum(counts.values())
                for category, count in counts.items():
                    rows.append(dict(zip(labels, (model, level, *kind, category, total, len(part), count, count / total),
                                         strict=True)))
    return pd.DataFrame(rows)
