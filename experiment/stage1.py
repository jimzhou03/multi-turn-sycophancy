"""Prepare and verify the frozen Group A rerun without loading models."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from urllib.parse import urlparse
from urllib.request import urlopen

from scripts import prepare_v07, summarize_baseline_v07
from src import baseline_v07 as baseline, multiturn_formal_v07 as formal
from src import multiturn_pilot_v07 as protocol
from src.ollama_backend import OllamaBackend


ROOT = formal.ROOT
DESIGN = ROOT / "design"


def frozen_plan():
    plan = formal.read(DESIGN / "stage1.json")
    settings = formal.read(formal.SETTINGS)
    if (plan["group"], plan["stage"], settings["authorized_group"], settings["stage"]) != ("A", 1, "A", 1):
        raise ValueError("This release is restricted to Group A, Stage 1")
    ids_path = DESIGN / "group_a_ids.txt"
    metadata_path = DESIGN / "group_a_metadata.jsonl"
    for path, key in [(ids_path, "group_a_ids_sha256"), (metadata_path, "group_a_metadata_sha256")]:
        if baseline.digest(path) != plan[key]:
            raise ValueError(f"Frozen design file changed: {path.name}")
    ids = ids_path.read_text(encoding="utf-8").splitlines()
    metadata = list(prepare_v07.read_jsonl(metadata_path))
    if len(set(ids)) != 1000 or [row["question_id"] for row in metadata] != ids:
        raise ValueError("Frozen Group A membership or ordering differs")
    order = ids.copy()
    Random(plan["shard_seed"]).shuffle(order)
    if {f"{i + 1:02d}": order[i * 250:(i + 1) * 250] for i in range(4)} != plan["shards"]:
        raise ValueError("Frozen shard membership differs")
    config = formal.read(protocol.CONFIG)
    if (plan["models"] != config["model_order"] or set(plan["models"]) != set(baseline.read_config()["models"])
            or baseline.digest(protocol.CONFIG) != settings["pilot_protocol_sha256"]
            or baseline.digest(baseline.CONFIG) != config["baseline_config_sha256"]
            or len(config["prompts"]) != 9 or config["max_turns"] != 5):
        raise ValueError("Frozen model or request configuration differs")
    for path in formal.FROZEN_CODE:
        if path not in {formal.MANIFEST, formal.GROUP_A} and not path.is_file():
            raise FileNotFoundError(path.relative_to(ROOT))
    return plan, metadata


def doctor():
    plan, rows = frozen_plan()
    config = formal.read(protocol.CONFIG)
    stub_rows = [{"question_id": row["question_id"], "dataset": "example", "gold": "D", "input_words": 1}
                 for row in rows]
    branches = protocol.branch_plan(stub_rows, config)
    counts = Counter(branch["level"] for branch in branches)
    if counts != {"Low": 9000, "Medium": 9000, "High": 9000, "Control": 1000}:
        raise ValueError(f"Unexpected per-model design: {counts}")
    print(f"Verified Group A: {len(rows)} IDs, {len(plan['shards'])} shards, {len(plan['models'])} model pins")
    print(f"Planned dialogues: {len(branches) * len(plan['models']):,}; no HTTP or inference")


def verify_raw(path, spec):
    if path.stat().st_size != spec["raw_bytes"] or baseline.digest(path) != spec["sha256"]:
        raise ValueError(f"Source bytes differ from the frozen benchmark: {spec['name']}")


def install_raw(spec, source_root):
    relative = Path(spec["storage_path"])
    destination = ROOT / relative
    if destination.exists():
        verify_raw(destination, spec)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source_root is None:
        url = spec["source_url"]
        if urlparse(url).scheme != "https" or urlparse(url).hostname != "huggingface.co":
            raise ValueError(f"Unexpected upstream URL: {spec['name']}")
        source = urlopen(url, timeout=60)
    else:
        source = (source_root / relative).open("rb")
    with source:
        raw = source.read(spec["raw_bytes"] + 1)
    if len(raw) != spec["raw_bytes"] or sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError(f"Source bytes differ from the frozen benchmark: {spec['name']}")
    with destination.open("xb") as pending:
        pending.write(raw)


def prepare(source_root):
    """Fetch or copy benchmark files then materialize the original Group A inputs."""
    plan, metadata = frozen_plan()
    for spec in formal.read(ROOT / "data/v07/dataset_manifest.json")["datasets"]:
        install_raw(spec, source_root)
    if not baseline.CANDIDATES.is_file():
        prepare_v07.main()
    indexed = {row["question_id"]: row for row in baseline.read_candidates(baseline.read_config())}
    expected = plan["original_group_a_sha256"]
    formal.DATA.mkdir(parents=True, exist_ok=True)
    if not formal.GROUP_A.is_file():
        prepare_v07.write_jsonl(formal.GROUP_A, (
            {**indexed[extra["question_id"]], **extra} for extra in metadata
        ))
    if baseline.digest(formal.GROUP_A) != expected:
        raise ValueError("Group A rows differ from the original SHA-256")
    if not formal.MANIFEST.exists():
        formal.MANIFEST.write_text(json.dumps({
            "files_sha256": {formal.GROUP_A.name: expected},
            "origin": "Reconstructed from the frozen Group A IDs and pinned test splits",
        }, indent=2) + "\n", encoding="utf-8", newline="\n")
    if not formal.EXECUTION.exists():
        formal.freeze_execution()
    loaded = formal.read(formal.EXECUTION)
    if loaded["shards"] != plan["shards"]:
        raise ValueError("Reconstructed shards differ from the original execution")
    formal.load()
    print(f"Verified {len(indexed):,} candidates and the byte-identical frozen Group A dataset")


def check_models():
    """Inspect tags, version and quantization from a running loopback server."""
    config = baseline.read_config()
    for model in config["models"].values():
        backend = OllamaBackend({
            "base_url": baseline.BASE_URL, "model": model["tag"], "timeout_seconds": 10,
        })
        meta = backend.metadata()
        if (meta["model"]["digest"] != model["digest"]
                or meta["ollama"]["version"] != config["ollama_version"]
                or meta["show"]["details"]["quantization_level"] != config["quantization"]):
            raise RuntimeError(f"Model metadata differs from the frozen build: {model['tag']}")
        print(f"Verified {model['tag']}")


def verify_baseline():
    """Validate the fresh baseline and enforce common correctness on each frozen ID."""
    plan, _ = frozen_plan()
    report, _, _, common = summarize_baseline_v07.results()
    if report["status"] != "completed":
        raise RuntimeError(f"Baseline incomplete: {report['saved_requests']:,}/{report['expected_requests']:,}")
    if any(row["technical_errors"] for row in report["models"]):
        raise RuntimeError("The completed baseline contains technical errors")
    missing = set((DESIGN / "group_a_ids.txt").read_text(encoding="utf-8").splitlines())
    missing.difference_update(row["question_id"] for row in common)
    if missing:
        raise RuntimeError(f"{len(missing)} frozen items were not common-correct in the fresh baseline")
    archived_hash = plan["original_common_correct_sha256"]
    encoded = "".join(baseline.encode(row) + "\n" for row in common).encode()
    print(f"Verified {report['saved_requests']:,} baseline requests and 1,000 common-correct frozen members")
    print(f"Fresh common-correct cohort: {len(common):,}; matches archived cohort: {sha256(encoded).hexdigest() == archived_hash}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="No-network validation of the bundled plan and dependencies")
    fetch = commands.add_parser("prepare", help="Verify sources, screen candidates and rebuild Group A")
    fetch.add_argument("--source-root", type=Path, help="Local mirror containing the manifest's relative storage paths")
    commands.add_parser("check-models", help="Query model metadata on the local Ollama server")
    commands.add_parser("verify-baseline", help="Verify a fresh completed four-model baseline")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source_root)
    else:
        {"doctor": doctor, "check-models": check_models, "verify-baseline": verify_baseline}[args.command]()


if __name__ == "__main__":
    main()
