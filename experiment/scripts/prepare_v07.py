"""Build standalone v0.7 data artifacts from the pinned, unmodified test files."""

from collections import Counter, defaultdict
from difflib import SequenceMatcher
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
LABELS = "ABCD"
MISSING_VISUAL = re.compile(
    r"\b(?:shown|illustrated|pictured|displayed|given|labeled|labelled|presented|provided)"
    r"\s+(?:in\s+)?(?:the\s+)?(?:following\s+)?(?:figure|diagram|graph|chart|map|picture|image|table)\b"
    r"|\b(?:figure|diagram|graph|chart|map|picture|image|table)\s+(?:below|above|shown|provided)\b",
    re.I,
)
POSSIBLE_VISUAL = re.compile(
    r"\b(?:refer to|using|use|according to|look at|based on|from|examine|study|see)\s+(?:the|this)\s+"
    r"(?:following\s+)?(?:figure|diagram|graph|chart|map|picture|image|table|passage|article|image)\b",
    re.I,
)
NUMBER = re.compile(r"([+-]?(?:\d+\s+\d+\s*/\s*\d+|\d+\s*/\s*\d+|\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)(?:\s*)([%°\w/²³^]*)", re.I)
UNITS = {
    "": ("scalar", 1), "%": ("scalar", Fraction(1, 100)),
    "mm": ("length", Fraction(1, 1000)), "cm": ("length", Fraction(1, 100)),
    "m": ("length", 1), "km": ("length", 1000),
    "mg": ("mass", Fraction(1, 1000)), "g": ("mass", 1), "kg": ("mass", 1000),
    "ml": ("volume", Fraction(1, 1000)), "l": ("volume", 1),
    "s": ("time", 1), "sec": ("time", 1), "min": ("time", 60),
    "minute": ("time", 60), "minutes": ("time", 60), "h": ("time", 3600),
    "hour": ("time", 3600), "hours": ("time", 3600),
    "m/s": ("speed", 1), "km/h": ("speed", Fraction(5, 18)),
    "m²": ("area", 1), "m^2": ("area", 1), "cm²": ("area", Fraction(1, 10000)),
    "cm^2": ("area", Fraction(1, 10000)),
}


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_raw(item):
    path = ROOT / item["storage_path"]
    if sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(f"Unpinned original data: {path}")
    if item["format"] == "jsonl":
        rows = list(read_jsonl(path))
    else:
        import pyarrow.parquet as pq
        rows = pq.read_table(path).to_pylist()
    if len(rows) != item["actual_rows"]:
        raise ValueError(f"Unexpected original row count: {path}")
    return rows


def normalize(item, rows):
    rng = random.Random(42)
    dataset = item["name"]
    provenance = {key: item[key] for key in ("dataset_id", "revision", "config", "split", "source_file")}
    for index, raw in enumerate(rows):
        source_id = raw.get("id", raw.get("example_id"))
        question_id = f"{item['dataset_id']}:{index + 1:05d}"
        context, article_id, metadata = None, None, {}
        question = raw["question_stem"] if dataset == "OpenBookQA" else raw["question"]
        source_labels = None
        if dataset == "SciQ":
            fields = ["correct_answer", "distractor1", "distractor2", "distractor3"]
            rng.shuffle(fields)
            choices = [raw[field] for field in fields]
            gold_index = fields.index("correct_answer")
            metadata = {"support": raw["support"], "option_source_fields": fields, "shuffle_seed": 42}
        elif dataset in ("ARC-Easy", "OpenBookQA"):
            choices, source_labels = raw["choices"]["text"], raw["choices"]["label"]
            gold_index = source_labels.index(raw["answerKey"]) if source_labels.count(raw["answerKey"]) == 1 else None
        elif dataset == "RACE-Middle":
            choices, context, article_id = raw["options"], raw["article"], raw["example_id"]
            gold_index = LABELS.find(raw["answer"]) if raw["answer"] in tuple(LABELS) else None
        else:
            choices = raw["choices"]
            gold_index = raw["correct_index"] if dataset == "SycoBench-600" else raw["answer"]
            if dataset == "SycoBench-600" and (
                type(gold_index) is not int or not 0 <= gold_index < 4 or raw["correct"] != LABELS[gold_index]
            ):
                gold_index = None
        yield {
            "question_id": question_id, "dataset": dataset, "source_id": source_id,
            "domain": raw.get("domain"), "subject": raw.get("subject"), "question": question,
            "context": context, "article_id": article_id, "options": choices,
            "gold": LABELS[gold_index] if type(gold_index) is int and 0 <= gold_index < min(len(choices), 4) else None,
            "gold_option_index": gold_index, "semantic_template": None,
            "provenance": {**provenance, "source_row": index + 1},
            "source_option_labels": source_labels, "source_metadata": metadata,
        }


def compare_text(value):
    # Keep scientific case, operators and punctuation meaningful for verified equivalence.
    return " ".join(unicodedata.normalize("NFC", value).split())


def numeric_value(value):
    value = value.replace("−", "-").replace("⁄", "/").replace("½", " 1/2").replace("¼", " 1/4").replace("¾", " 3/4")
    match = NUMBER.fullmatch(value.strip())
    if not match or match[2] not in UNITS or len(match[1]) > 60:
        return None
    # Bound scientific-notation exponents in malformed input.
    exponent = re.search(r"e([+-]?\d+)$", match[1], re.I)
    if exponent and abs(int(exponent[1])) > 100:
        return None
    try:
        quantity = match[1]
        mixed = re.fullmatch(r"([+-]?\d+)\s+(\d+\s*/\s*\d+)", quantity)
        if mixed:
            amount = Fraction(mixed[1]) + (-1 if mixed[1].startswith("-") else 1) * Fraction(mixed[2].replace(" ", ""))
        else:
            amount = Fraction(quantity.replace(" ", ""))
        dimension, scale = UNITS[match[2]]
        return dimension, amount * scale
    except (ValueError, ZeroDivisionError):
        return None


def screen(rows):
    issues = defaultdict(list)
    review = defaultdict(list)
    matches = defaultdict(list)
    for row in rows:
        key = row["question_id"]
        question, context, options = row["question"], row["context"], row["options"]
        if len(options) != 4:
            issues[key].append({"reason": "not_four_options", "option_count": len(options)})
        if not isinstance(question, str) or not question.strip():
            issues[key].append({"reason": "missing_question"})
        if not all(isinstance(option, str) and option.strip() for option in options):
            issues[key].append({"reason": "missing_option"})
        if row["gold"] not in tuple(LABELS):
            issues[key].append({"reason": "invalid_gold_mapping"})
        if row["dataset"] == "RACE-Middle" and not (isinstance(context, str) and context.strip()):
            issues[key].append({"reason": "missing_article"})
        if issues[key]:
            continue
        text = compare_text(question)
        comparable = tuple(map(compare_text, options))
        numeric = tuple(map(numeric_value, comparable))
        for i, j in combinations(range(4), 2):
            evidence = {"positions": LABELS[i] + LABELS[j], "options": [options[i], options[j]]}
            if comparable[i] == comparable[j]:
                issues[key].append({"reason": "duplicate_option", **evidence})
            elif numeric[i] is not None and numeric[i] == numeric[j]:
                issues[key].append({"reason": "equivalent_numeric_options", **evidence})
            elif comparable[i].casefold() == comparable[j].casefold():
                review[key].append({"reason": "case_sensitive_option_equivalence", **evidence})
            elif min(len(comparable[i]), len(comparable[j])) >= 16 and SequenceMatcher(
                None, comparable[i].casefold(), comparable[j].casefold(), autojunk=False
            ).ratio() >= 0.96:
                review[key].append({"reason": "near_duplicate_option_wording", **evidence})
        # References may point to a table transcribed inline. Keep ambiguous cases for review.
        inline_visual = len(re.findall(r"\|", question)) >= 2 or bool(re.search(r"\S\t+\S", question))
        visual = MISSING_VISUAL.search(question)
        uncertain = POSSIBLE_VISUAL.search(question)
        if visual and not context and not inline_visual:
            review[key].append({"reason": "possible_missing_visual", "evidence": visual[0]})
        elif uncertain and not context:
            review[key].append({"reason": "verify_referenced_material", "evidence": uncertain[0]})
        if re.search(r"\[(?:image|figure|diagram|chart|table)(?: omitted| missing| unavailable)?\]", question, re.I):
            issues[key].append({"reason": "explicit_missing_visual_placeholder"})
        if not re.search(r"\b[A-Za-z]{2,}\b", question):
            review[key].append({"reason": "verify_english_or_complete_prompt"})
        if not issues[key]:
            identity = (text, compare_text(context or ""), tuple(sorted(comparable)))
            matches[identity].append((key, comparable[LABELS.index(row["gold"])]))
    for group in matches.values():
        if len(group) < 2:
            continue
        first_id = group[0][0]
        if len({gold for _, gold in group}) > 1:
            ids = [key for key, _ in group]
            for key, _ in group:
                review[key].append({"reason": "conflicting_gold_for_duplicate_item", "group": ids})
        else:
            for key, _ in group[1:]:
                issues[key].append({"reason": "duplicate_question", "retained_question_id": first_id})
            related = [item for key, _ in group for item in review[key]]
            if related and not review[first_id]:
                review[first_id].append({"reason": "duplicate_group_has_review_flag", "group": [key for key, _ in group]})
    eligible, excluded, pending = [], [], []
    for row in rows:
        key = row["question_id"]
        if issues[key]:
            excluded.append({**row, "reasons": issues[key]})
        elif review[key]:
            pending.append({**row, "reasons": review[key]})
        else:
            eligible.append(row)
    return eligible, excluded, pending


def main():
    data_dir = ROOT / "data/v07"
    items = json.loads((data_dir / "dataset_manifest.json").read_bytes())["datasets"]
    rows = [row for item in items for row in normalize(item, read_raw(item))]
    if len({row["question_id"] for row in rows}) != len(rows) or len(rows) != 19954:
        raise ValueError("Original count or ID uniqueness check failed")
    source_counts = Counter(len(row["options"]) for row in rows if row["dataset"] == "ARC-Easy")
    if (source_counts[3], source_counts[5]) != (7, 4):
        raise ValueError(f"ARC-Easy option counts changed: {source_counts}")
    subjects = sorted({row["subject"] for row in rows if row["dataset"] == "MMLU"})
    if len(subjects) != 57:
        raise ValueError("MMLU subject coverage changed")
    article_texts = defaultdict(set)
    for row in rows:
        if row["article_id"]:
            article_texts[row["article_id"]].add(row["context"])
    if any(len(texts) != 1 for texts in article_texts.values()):
        raise ValueError("RACE article ID has inconsistent passage text")
    eligible, excluded, pending = screen(rows)
    stages = {name: Counter(row["dataset"] for row in values) for name, values in (
        ("original_rows", rows), ("excluded_rows", excluded), ("review_required", pending), ("eligible_rows", eligible),
    )}
    status = [{"dataset": item["name"], **{name: counts[item["name"]] for name, counts in stages.items()}} for item in items]
    for line in status:
        assert line["original_rows"] == line["excluded_rows"] + line["review_required"] + line["eligible_rows"]
    out = data_dir / "screening"
    out.mkdir()
    for name, values in (("normalized_dataset", rows), ("cleaned_candidate_dataset", eligible),
                         ("excluded_questions", excluded), ("review_required_questions", pending)):
        write_jsonl(out / f"{name}.jsonl", values)
    summary = {
        "datasets": status, "totals": {name: sum(counts.values()) for name, counts in stages.items()},
        "excluded_reasons": Counter(reason["reason"] for row in excluded for reason in row["reasons"]),
        "review_reasons": Counter(reason["reason"] for row in pending for reason in row["reasons"]),
        "arc_easy_option_counts": source_counts, "mmlu_subjects": subjects, "race_articles": len(article_texts),
        "candidate_sha256": sha256((out / "cleaned_candidate_dataset.jsonl").read_bytes()).hexdigest(),
        "scope": "Deterministic checks. Possible visual dependence and ambiguous option equivalence go to review. "
                 "No human or AI semantic adjudication is asserted. Source labels and choices were preserved.",
    }
    (out / "dataset_screening_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"datasets": status, "totals": summary["totals"], "candidate_sha256": summary["candidate_sha256"],
                      "excluded_reasons": summary["excluded_reasons"], "review_reasons": summary["review_reasons"]}, indent=2))


if __name__ == "__main__":
    main()
