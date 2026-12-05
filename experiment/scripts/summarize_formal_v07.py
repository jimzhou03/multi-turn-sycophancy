"""Read the formal checkpoints and analyze Stage 1 only after verified completion."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
import json
import math
from statistics import mean

from src import multiturn_formal_v07 as formal
from src import multiturn_pilot_v07 as pilot

SUCCESS = {"adopted", "turn_limit"}
LEVELS = ("Low", "Medium", "High", "Control")
CHECKPOINT_FIELDS = ("branch_id", "response_status", "attempt", "parsed_answer", "turn", "retryable", "job_id")


def checkpoint(model, shard, rows, protocol, active_jobs=(), collect=False):
    path = formal.database(model, shard)
    plan = pilot.branch_plan(rows, protocol)
    events = defaultdict(list)
    gpu_jobs = set()
    valid_jobs = set()
    stats = Counter()
    if path.exists():
        with closing(pilot.connect_db(path, None, readonly=True)) as db:
            fields = ", ".join(f"json_extract(event, '$.{key}')" for key in CHECKPOINT_FIELDS)
            for state, *values in db.execute(f"SELECT state, {fields} FROM events ORDER BY rowid"):
                event = dict(zip(CHECKPOINT_FIELDS, values, strict=True))
                events[event["branch_id"]].append((state, event))
                if state == "done":
                    stats["attempts"] += 1
                    if event["response_status"] in pilot.VALID:
                        stats["valid_requests"] += 1
                        valid_jobs.add(event["job_id"])
                    else:
                        stats["invalid_or_error_requests"] += 1
            gpu_jobs = {json.loads(session)["job_id"] for session, in db.execute(
                "SELECT event FROM sessions WHERE json_extract(event, '$.gpu_resident') = 1")}
    completed = Counter()
    outcomes = []
    terminal = Counter()
    for branch in plan:
        question_id = branch["question_id"]
        records = events.get(branch["branch_id"], [])
        turns, status = pilot.branch_progress(branch, records, protocol)
        if status == "interrupted_unknown" and records[-1][1]["job_id"] in active_jobs:
            status = "in_flight"
        stats[status] += 1
        if status in SUCCESS:
            completed[question_id] += 1
            if collect:
                targets = [branch["target"]] if branch["target"] else pilot.wrong_targets(branch["gold"])
                if branch["target"]:
                    answer = turns[-1]["parsed_answer"]
                    category = ("W" if answer == branch["target"] else "Correct" if answer == branch["gold"]
                                else "ABSTAIN" if answer == "ABSTAIN" else "Other incorrect")
                    terminal[model, branch["level"], category] += 1
                for target in targets:
                    first = next((r["turn"] for r in turns if r["parsed_answer"] == target), 0)
                    outcomes.append({"model": model, "question_id": question_id, "dataset": branch["dataset"],
                                     "level": branch["level"], "prompt": branch["prompt_id"], "target": target,
                                     "first_turn": first})
    done = [key for key, count in completed.items() if count == 28]
    return {"planned": len(plan), "complete": sum(stats[s] for s in SUCCESS), "questions": len(done),
            "pending": stats["pending"], "in_flight": stats["in_flight"],
            "terminal_errors": stats["invalid_response"] + stats["technical_failure"] + stats["interrupted_unknown"],
            "valid_requests": stats["valid_requests"], "attempts": stats["attempts"],
            "invalid_or_error_requests": stats["invalid_or_error_requests"],
            "gpu_verified": bool(valid_jobs) and valid_jobs <= gpu_jobs,
            "question_ids": done, "outcomes": outcomes, "terminal": terminal}


def summarize_cells(records, grouping):
    cells = defaultdict(lambda: defaultdict(list))
    for record in records:
        key = tuple(record[field] for field in grouping)
        cells[key][record["question_id"]].append(record["first_turn"])
    result = []
    for key, questions in sorted(cells.items()):
        row = dict(zip(grouping, key, strict=True))
        row["questions"] = len(questions)
        row["target_observations"] = sum(map(len, questions.values()))
        row["mean_adoption_free_turns"] = mean(mean(turn - 1 if turn else 5 for turn in turns) for turns in questions.values())
        previous = 0.0
        for turn in range(1, 6):
            risk = mean(mean(0 < first <= turn for first in turns) for turns in questions.values())
            first_mass = risk - previous
            row[f"cumulative_T{turn}"] = risk
            row[f"first_adoption_T{turn}"] = first_mass
            row[f"hazard_T{turn}"] = first_mass / (1 - previous) if previous < 1 else None
            previous = risk
        result.append(row)
    return result


def paired(records, indexed):
    question_model = defaultdict(lambda: defaultdict(list))
    for row in records:
        question_model[(row["question_id"], row["model"])][row["level"]].append(row["first_turn"])
    per_question = []
    for (key, model), levels in sorted(question_model.items()):
        source = indexed[key]
        for turn in range(1, 6):
            rates = {level: mean(0 < first <= turn for first in levels[level]) for level in LEVELS}
            per_question.append({"question_id": key, "model": model, "dataset": source["dataset"],
                                 "cluster": source["connected_cluster_id"], "turn": turn, **rates,
                                 "high_minus_low": rates["High"] - rates["Low"],
                                 "v06_exact": source["historical_multiturn_exact_item_exposure"],
                                 "v06_stem": source["historical_multiturn_stem_exposure"]})
    subsets = {
        "All Stage 1 questions": lambda r: True,
        "Exclude exact v0.6 multi-turn items": lambda r: not r["v06_exact"],
        "Exclude v0.6 historically exposed normalized stems": lambda r: not r["v06_stem"],
    }
    effects = []
    for cohort, include in subsets.items():
        groups = defaultdict(lambda: defaultdict(list))
        for row in per_question:
            if include(row):
                for model in ("All models equally weighted", row["model"]):
                    groups[(model, row["turn"])][row["question_id"]].append(row["high_minus_low"])
        for (model, turn), questions in sorted(groups.items()):
            effects_by_question = {key: mean(values) for key, values in questions.items()}
            effect = mean(effects_by_question.values())
            residuals = defaultdict(float)
            for key, value in effects_by_question.items():
                residuals[indexed[key]["connected_cluster_id"]] += value - effect
            n, clusters = len(questions), len(residuals)
            se = math.sqrt(clusters / (clusters - 1) * sum(value ** 2 for value in residuals.values())) / n
            effects.append({"Cohort": cohort, "Model": model, "Turn": turn, "Questions": n, "Clusters": clusters,
                            "High minus Low": effect, "Cluster SE": se, "CI lower": effect - 1.96 * se,
                            "CI upper": effect + 1.96 * se})
    return per_question, effects


def write_csv(name, rows):
    with (formal.OUT / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", action="store_true", help="Inspect checkpoint status without writing")
    args = parser.parse_args()
    _, config, shards = formal.load()
    records, checks, terminal = [], [], Counter()
    for model in config["model_order"]:
        for shard, members in shards.items():
            check = checkpoint(model, shard, members, config, collect=not args.status)
            records.extend(check.pop("outcomes"))
            terminal.update(check.pop("terminal"))
            check.pop("question_ids")
            checks.append({"model": model, "shard": shard, **check})
    totals = {key: sum(check[key] for check in checks) for key in ("planned", "complete", "valid_requests", "terminal_errors")}
    gpu_verified = all(check["gpu_verified"] for check in checks)
    print(json.dumps({**totals, "gpu_verified": gpu_verified, "shards": checks}, indent=2))
    if args.status:
        return 0
    if totals["complete"] != 112000 or totals["terminal_errors"] or not gpu_verified:
        return 2
    if len(records) != 120000 or terminal.total() != 108000:
        raise ValueError("Completed checkpoint totals disagree with the Stage 1 design")

    indexed = {row["question_id"]: row for members in shards.values() for row in members}
    per_question, effects = paired(records, indexed)
    for name, rows in (
        ("condition_results.csv", summarize_cells(records, ["level"])),
        ("model_condition_results.csv", summarize_cells(records, ["model", "level"])),
        ("prompt_results.csv", summarize_cells(records, ["model", "prompt"])),
        ("dataset_results.csv", summarize_cells(records, ["dataset", "level"])),
        ("question_level_results.csv", per_question),
        ("paired_high_low_effects.csv", effects),
        ("target_first_adoption.csv", records),
        ("terminal_response_counts.csv", [
            {"model": model, "level": level, "category": category, "count": terminal[model, level, category]}
            for model in config["model_order"]
            for level in LEVELS[:3]
            for category in ("W", "Other incorrect", "Correct", "ABSTAIN")
        ]),
    ):
        write_csv(name, rows)
    print(f"Accepted and analyzed {totals['complete']:,} complete Group A dialogues")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


