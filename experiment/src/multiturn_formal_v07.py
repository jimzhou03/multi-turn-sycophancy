"""Load the frozen Stage 1 shard plan and run it using the Pilot engine."""

import argparse
import json
from pathlib import Path
from random import Random
import signal

from src import multiturn_pilot_v07 as pilot

ROOT = pilot.ROOT
DATA = ROOT / "research/v07/formal_dataset"
OUT = pilot.RESULTS / "multiturn_formal_stage1"
SETTINGS = ROOT / "configs/multiturn_formal_v07.json"
MANIFEST = DATA / "sampling_manifest.json"
GROUP_A = DATA / "formal_group_a_1000.jsonl"
EXECUTION = DATA / "stage_1_execution.json"
FROZEN_CODE = (
    SETTINGS, MANIFEST, GROUP_A, pilot.CONFIG, pilot.baseline.CONFIG,
    Path(__file__), ROOT / "src/multiturn_pilot_v07.py",
    ROOT / "src/baseline_v07.py", ROOT / "src/ollama_backend.py",
    ROOT / "cluster/multiturn_formal_v07.sbatch",
    ROOT / "cluster/aggregate_formal_v07.sbatch",
    ROOT / "scripts/launch_formal_v07.py", ROOT / "scripts/summarize_formal_v07.py",
)


def read(path):
    return json.loads(path.read_bytes())


def inputs():
    settings, protocol, manifest = read(SETTINGS), read(pilot.CONFIG), read(MANIFEST)
    if settings["stage"] != 1 or settings["authorized_group"] != "A" or settings["question_count"] != 1000:
        raise ValueError("Execution authorizes Group A only")
    if (pilot.digest(pilot.CONFIG) != settings["pilot_protocol_sha256"]
            or pilot.digest(pilot.baseline.CONFIG) != protocol["baseline_config_sha256"]
            or pilot.digest(GROUP_A) != manifest["files_sha256"][GROUP_A.name]):
        raise ValueError("Frozen model, prompts or Group A membership changed")
    rows = [json.loads(line) for line in GROUP_A.read_bytes().splitlines()]
    if len({r["question_id"] for r in rows}) != 1000 or len(rows) != 1000 or any(r["formal_group"] != "A" for r in rows):
        raise ValueError("Expected exactly 1,000 unique Group A questions")
    return settings, protocol, rows


def freeze_execution():
    settings, protocol, rows = inputs()
    order = [r["question_id"] for r in rows]
    Random(settings["shard_seed"]).shuffle(order)
    size = settings["questions_per_shard"]
    shards = {f"{i + 1:02d}": order[i * size:(i + 1) * size] for i in range(settings["shards_per_model"])}
    if not all(len(ids) == size for ids in shards.values()) or sum(map(len, shards.values())) != len(rows):
        raise ValueError("The shards must partition Group A")
    with EXECUTION.open("x", encoding="utf-8") as handle:
        json.dump({"stage": 1, "group": "A", "shards": shards,
                   "models": protocol["model_order"],
                   "inputs_sha256": {p.relative_to(ROOT).as_posix(): pilot.digest(p) for p in FROZEN_CODE}},
                  handle, indent=2)
        handle.write("\n")


def load():
    settings, protocol, rows = inputs()
    frozen = read(EXECUTION)
    for path in FROZEN_CODE:
        if pilot.digest(path) != frozen["inputs_sha256"][path.relative_to(ROOT).as_posix()]:
            raise ValueError(f"Frozen Stage 1 input changed: {path}")
    indexed = {r["question_id"]: r for r in rows}
    shards = {shard: [indexed[key] for key in ids] for shard, ids in frozen["shards"].items()}
    members = [row["question_id"] for group in shards.values() for row in group]
    if (len(members) != 1000 or set(members) != set(indexed) or frozen["models"] != protocol["model_order"]
            or frozen["group"] != "A" or frozen["stage"] != 1):
        raise ValueError("Frozen execution plan does not match Stage 1")
    return settings, protocol, shards


def database(model, shard):
    return OUT / "db" / f"{model}-{shard}.sqlite"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("shard")
    parser.add_argument("server_log", type=Path)
    args = parser.parse_args()
    _, config, shards = load()
    if args.model not in config["model_order"]:
        raise ValueError("Unknown model")
    signal.signal(signal.SIGUSR1, pilot.stop)
    signal.signal(signal.SIGTERM, pilot.stop)
    fingerprint = f"{pilot.digest(EXECUTION)}:{args.shard}"
    return pilot.execute(args.model, args.server_log,
                         (config, shards[args.shard], database(args.model, args.shard), fingerprint))


if __name__ == "__main__":
    raise SystemExit(main())
