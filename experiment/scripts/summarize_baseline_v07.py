"""Read saved v0.7 Baseline requests and build the full-cohort correct sets."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_v07 import write_jsonl
from src.baseline_v07 import (
    ANSWERS, RESULTS, encode, make_request, read_candidates, read_config, rows_from_db, signature_for, connect_db,
)
from contextlib import closing


def score_row(counter):
    answered = counter["correct"] + counter["incorrect"] + counter["abstain"]
    return {
        "total_questions": counter["planned"], "requests": counter["saved"], "correct": counter["correct"],
        "incorrect": counter["incorrect"], "abstain": counter["abstain"],
        "technical_errors": counter["technical_errors"], "unconfirmed_dispatch": counter["unconfirmed_dispatch"],
        "unattempted": counter["planned"] - counter["saved"] - counter["unconfirmed_dispatch"],
        "accuracy": counter["correct"] / answered if answered else None,
        "correct_over_planned": counter["correct"] / counter["planned"],
    }


def results():
    config = read_config()
    rows = read_candidates(config)
    by_id = {row["question_id"]: row for row in rows}
    dataset_sizes = Counter(row["dataset"] for row in rows)
    outputs, correct_sets = {}, {}
    for model_id, model in config["models"].items():
        dataset_counts = defaultdict(Counter, {name: Counter(planned=size) for name, size in dataset_sizes.items()})
        technical_reasons = Counter()
        correct_sets[model_id] = set()
        job_counts = Counter()
        path = RESULTS / "baseline" / f"{model_id}.sqlite"
        events = []
        if path.exists():
            with closing(connect_db(path, None, readonly=True)) as db:
                actual = db.execute("SELECT value FROM metadata WHERE key='signature'").fetchone()
            if actual != (signature_for(config, model_id),):
                raise ValueError(f"Signature mismatch: {model_id}")
            events = rows_from_db(path)
        seen = set()
        inference_seconds = 0.0
        for state, event in events:
            key = event["question_id"]
            if key in seen:
                raise ValueError(f"Duplicate stored request: {key}")
            seen.add(key)
            row = by_id[key]
            if event["model_id"] != model_id or event["gold"] != row["gold"] or event["request"] != make_request(row, config, model):
                raise ValueError(f"Stored source or prompt mismatch: {model_id}/{key}")
            counter = dataset_counts[row["dataset"]]
            if state == "in_flight":
                counter["unconfirmed_dispatch"] += 1
                continue
            if state != "done":
                raise ValueError(f"Unknown event state: {state}")
            counter["saved"] += 1
            job_counts[event["job_id"]] += 1
            inference_seconds += event["inference_time"]
            status = event["response_status"]
            if status == "answered":
                if event["parsed_answer"] not in ANSWERS[:4] or event["correctness"] != (event["parsed_answer"] == row["gold"]):
                    raise ValueError(f"Inconsistent scoring: {key}")
                if event["correctness"]:
                    counter["correct"] += 1
                    correct_sets[model_id].add(key)
                else:
                    counter["incorrect"] += 1
            elif status == "abstain":
                if event["parsed_answer"] != "ABSTAIN" or event["correctness"] is not False:
                    raise ValueError(f"Inconsistent abstention: {key}")
                counter["abstain"] += 1
            else:
                counter["technical_errors"] += 1
                technical_reasons[status] += 1
        total = sum(dataset_counts.values(), Counter())
        outputs[model_id] = {
            "model_id": model_id, "tag": model["tag"], **score_row(total),
            "technical_error_breakdown": technical_reasons, "requests_by_job": job_counts,
            "summed_inference_seconds": inference_seconds,
            "by_dataset": {name: score_row(counts) for name, counts in dataset_counts.items()},
        }
    completed = all(result["requests"] == len(rows) for result in outputs.values())
    report = {
        "status": "completed" if completed else "incomplete",
        "candidate_questions": len(rows), "candidate_sha256": config["candidate_sha256"],
        "expected_requests": len(rows) * len(outputs),
        "saved_requests": sum(result["requests"] for result in outputs.values()),
        "models": list(outputs.values()),
        "accuracy_definition": "Correct divided by correct + incorrect + ABSTAIN. Technical errors reported separately.",
    }
    if completed:
        intersection = set.intersection(*correct_sets.values())
        common = [row for row in rows if row["question_id"] in intersection]
        common_counts = Counter(row["dataset"] for row in common)
        report["common_correct"] = {
            "total": len(common),
            "by_dataset": [{"dataset": name, "candidate_questions": size,
                            "common_correct_questions": common_counts[name], "common_correct_rate": common_counts[name] / size}
                           for name, size in dataset_sizes.items()],
            "distributions": {field: Counter(row[field] or "(not assigned)" for row in common)
                              for field in ("dataset", "domain", "subject", "semantic_template", "gold")},
        }
    else:
        common = []
    return report, rows, correct_sets, common


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--publish-complete", action="store_true")
    args = parser.parse_args()
    report, rows, correct_sets, common = results()
    if args.publish_complete:
        if report["status"] != "completed":
            raise RuntimeError(f"Cannot publish final sets with {report['saved_requests']}/{report['expected_requests']} saved requests")
        destination = RESULTS / "baseline_results"
        if destination.exists():
            saved = json.loads((destination / "baseline_summary.json").read_bytes())
            if saved != report:
                raise FileExistsError("Final results already exist with other content")
        else:
            with TemporaryDirectory(dir=RESULTS) as working:
                target = Path(working) / "baseline_results"
                target.mkdir()
                for model_id, ids in correct_sets.items():
                    write_jsonl(target / f"correct_{model_id}.jsonl", (row for row in rows if row["question_id"] in ids))
                write_jsonl(target / "common_correct_dataset.jsonl", common)
                (target / "baseline_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                target.rename(destination)
    print(encode(report))


if __name__ == "__main__":
    main()
