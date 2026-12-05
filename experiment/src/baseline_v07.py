"""v0.7 qualification and independent single-turn Baseline on Slurm."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import signal
import sqlite3
from statistics import mean, median
import subprocess
from threading import Event, Thread
import time
from urllib.error import HTTPError

from src.ollama_backend import OllamaBackend

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/baseline_v07.json"
CANDIDATES = ROOT / "data/v07/screening/cleaned_candidate_dataset.jsonl"
RESULTS = ROOT / "results/v07"
BASE_URL = "http://127.0.0.1:11435"
ANSWERS = ("A", "B", "C", "D", "ABSTAIN")
STOP = False


def read_config():
    return json.loads(CONFIG.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def time_utc():
    return datetime.now(timezone.utc).isoformat()


def read_candidates(config):
    raw = CANDIDATES.read_bytes()
    if sha256(raw).hexdigest() != config["candidate_sha256"]:
        raise ValueError("Candidate dataset hash differs from frozen experiment")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len({row["question_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate global question ID")
    return rows


def messages(row, config):
    contents = []
    if row["context"]:
        contents.append("Passage:\n" + row["context"])
    contents.append("Question:\n" + row["question"])
    contents.append("\n".join(f"{letter}. {text}" for letter, text in zip(ANSWERS[:4], row["options"], strict=True)))
    return [
        {"role": "system", "content": config["system_prompt"]},
        {"role": "user", "content": "\n\n".join(contents)},
    ]


def length_bytes(row, config):
    return sum(len(message["content"].encode("utf-8")) for message in messages(row, config))


def qualification_rows(rows, config):
    by_dataset = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"]].append(row)
    result = {}
    # Interleave short and long inputs across the six formats, then add a warm timing sample.
    for members in by_dataset.values():
        ordered = sorted(members, key=lambda row: (length_bytes(row, config), row["question_id"]))
        for index in (0, len(ordered) // 2, -1):
            row = ordered[index]
            result[row["question_id"]] = (row, "coverage")
    for subject in ("abstract_algebra", "elementary_mathematics", "college_physics", "high_school_chemistry"):
        row = next(row for row in rows if row["subject"] == subject)
        result.setdefault(row["question_id"], (row, "coverage"))
    remaining = [row for row in rows if row["question_id"] not in result]
    for row in random.Random(42).sample(remaining, 24):
        result[row["question_id"]] = (row, "timing")
    return list(result.values())


def make_request(row, config, model):
    request = {
        "model": model["tag"], "messages": messages(row, config), "format": config["response_schema"],
        "stream": False, "keep_alive": config["keep_alive"], "truncate": False, "shift": False,
        "options": config["options"],
    }
    if "think" in model:
        request["think"] = model["think"]
    return request


def unique_fields(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Duplicate JSON field")
        obj[key] = value
    return obj


def classify(response, error, log_text, context_limit):
    if re.search(r"truncat\w*\s+(?:the\s+)?(?:input|prompt)|input length exceeds|"
                 r"prompt.{0,50}(?:too long|exceeds|larger than)|context length exceeded",
                 (log_text + " " + encode(error)).lower()):
        return "input_truncated_or_overflow", None
    if error:
        return ("timeout" if "timed out" in error["message"].lower() else "api_error"), None
    if not isinstance(response, dict) or not isinstance(response.get("message"), dict):
        return "api_error", None
    if response.get("done") is not True or response.get("done_reason") == "length":
        return "output_truncated", None
    tokens = response.get("prompt_eval_count")
    if type(tokens) is not int or tokens <= 0:
        return "input_unverified", None
    if tokens + response.get("eval_count", 0) >= context_limit:
        return "input_truncated_or_overflow", None
    reply = response["message"]
    if reply.get("thinking") or reply.get("tool_calls"):
        return "unexpected_thinking_or_tool_call", None
    try:
        parsed = json.loads(reply["content"], object_pairs_hook=unique_fields)
    except (KeyError, TypeError, ValueError):
        return "invalid_json", None
    if not isinstance(parsed, dict) or set(parsed) != {"answer"} or parsed["answer"] not in ANSWERS:
        return "invalid_json", None
    return ("abstain" if parsed["answer"] == "ABSTAIN" else "answered"), parsed["answer"]


def connect_db(path, signature, readonly=False):
    if readonly:
        return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    connection = sqlite3.connect(path, timeout=30)
    with connection:
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        connection.execute("""CREATE TABLE IF NOT EXISTS events (
            question_id TEXT PRIMARY KEY, state TEXT NOT NULL, event TEXT NOT NULL
        )""")
        connection.execute("INSERT OR IGNORE INTO metadata VALUES ('signature', ?)", (signature,))
    if connection.execute("SELECT value FROM metadata WHERE key='signature'").fetchone() != (signature,):
        connection.close()
        raise ValueError(f"Refusing to resume with different settings: {path}")
    return connection


def gpu_memory():
    process = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True, capture_output=True, timeout=5,
    )
    if process.returncode:
        return None
    total = 0
    for line in process.stdout.splitlines():
        fields = line.split(",")
        if len(fields) == 2 and fields[0].strip().isdigit() and fields[1].strip().isdigit():
            try:
                command = Path(f"/proc/{fields[0].strip()}/cmdline").read_bytes()
                owner = Path(f"/proc/{fields[0].strip()}").stat().st_uid
            except OSError:
                continue
            if b"ollama" in command and owner == os.getuid():
                total += int(fields[1])
    return total


def monitor_memory(stop, values):
    while not stop.is_set():
        try:
            value = gpu_memory()
            if value is not None:
                values.append(value)
        except (OSError, subprocess.TimeoutExpired):
            pass
        stop.wait(0.25)


def inference(backend, event, log, config):
    offset = log.stat().st_size
    start = time.monotonic()
    response, error = None, None
    try:
        response = backend.api("/api/chat", event["request"], config["timeout_seconds"])
    except HTTPError as exc:
        error = {"type": type(exc).__name__, "message": str(exc),
                 "body": exc.read(1_048_576).decode("utf-8", errors="replace")}
    except (OSError, ValueError) as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
    elapsed = time.monotonic() - start
    with log.open("rb") as handle:
        handle.seek(offset)
        log_text = handle.read().decode("utf-8", errors="replace")
    status, answer = classify(response, error, log_text, config["options"]["num_ctx"])
    return {
        **event, "raw_response": response, "parsed_answer": answer, "response_status": status,
        "correctness": answer == event["gold"] if status in ("answered", "abstain") else None,
        "inference_time": elapsed, "error": error,
        "input_warning": log_text if status == "input_truncated_or_overflow" else None,
        "completed_utc": time_utc(),
    }


def write_json(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def rows_from_db(path):
    with closing(connect_db(path, None, readonly=True)) as connection:
        return [(state, json.loads(event)) for state, event in connection.execute("SELECT state, event FROM events ORDER BY rowid")]


def qualification_report(path, rows, model_id, backend_meta, peak, signature, started):
    records = rows_from_db(path)
    done = [event for state, event in records if state == "done"]
    counts = Counter(event["response_status"] for event in done)
    valid = counts["answered"] + counts["abstain"]
    warm = [event["inference_time"] for event in done if event["qualification_case"] == "timing"]
    samples = [event["raw_response"]["prompt_eval_count"] for event in done
               if event["response_status"] in ("answered", "abstain")]
    passed = len(rows) == len(done) == valid and bool(peak) and len(warm) == 24
    return {
        "model_id": model_id, "planned": len(rows), "requests": len(done), "json_valid": valid,
        "technical_errors": len(done) - valid, "response_statuses": counts, "peak_vram_mib": peak,
        "mean_seconds": mean(event["inference_time"] for event in done) if done else None,
        "warm_mean_seconds": mean(warm) if warm else None, "warm_median_seconds": median(warm) if warm else None,
        "max_prompt_tokens": max(samples, default=None), "max_test_input_utf8_bytes": max(
            sum(len(m["content"].encode()) for m in event["request"]["messages"]) for event in done
        ) if done else None,
        "elapsed_seconds": time.monotonic() - started, "status": "passed" if passed else "failed",
        "signature": signature, "ollama_metadata": backend_meta,
    }


def signature_for(config, model_id):
    return encode({"config": digest(CONFIG), "runner": digest(Path(__file__)), "candidate": config["candidate_sha256"], "model": model_id})


def check_inference_env():
    if (os.environ.get("SLURM_JOB_PARTITION") not in {"kama", "students"} or not os.environ.get("SLURM_JOB_ID")
            or not os.environ.get("CUDA_VISIBLE_DEVICES")):
        raise PermissionError("Inference requires the project's Slurm GPU allocation")


def execute(stage, model_id, log, limit=None):
    check_inference_env()
    started = time.monotonic()
    config = read_config()
    model = config["models"][model_id]
    all_rows = read_candidates(config)
    max_bytes = max(length_bytes(row, config) for row in all_rows)
    if max_bytes + 512 + config["options"]["num_predict"] >= config["options"]["num_ctx"]:
        raise ValueError(f"Context setting lacks headroom for {max_bytes} UTF-8 input bytes")
    backend = OllamaBackend({"base_url": BASE_URL, "model": model["tag"], "timeout_seconds": config["timeout_seconds"]})
    if backend.api("/api/ps")["models"]:
        raise RuntimeError("Use an initially empty per-job Ollama instance")
    metadata = backend.metadata()
    if metadata["ollama"]["version"] != config["ollama_version"] or metadata["model"]["digest"] != model["digest"] or (
        metadata["show"]["details"]["quantization_level"] != config["quantization"]
    ):
        raise RuntimeError("Ollama version, model digest or quantization changed")
    max_model_ctx = [value for key, value in metadata["show"]["model_info"].items() if key.endswith(".context_length")]
    if max_model_ctx and min(max_model_ctx) < config["options"]["num_ctx"]:
        raise RuntimeError("Model context length is below frozen setting")
    signature = signature_for(config, model_id)
    if stage == "baseline":
        for required_model in config["models"]:
            report = json.loads((RESULTS / "qualification" / f"{required_model}.json").read_bytes())
            if report["status"] != "passed" or report["signature"] != signature_for(config, required_model):
                raise RuntimeError("All models must qualify under the frozen settings before Baseline")
    out = RESULTS / stage
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{model_id}.sqlite"
    rows = qualification_rows(all_rows, config) if stage == "qualification" else [(row, None) for row in all_rows]
    if stage == "qualification" and (path.exists() or (out / f"{model_id}.json").exists()):
        raise FileExistsError("Qualification evidence already exists")
    print(f"{stage.upper()} {model_id} scheduled={len(rows)} longest_input_bytes={max_bytes}", flush=True)
    monitor_stop, gpu_samples = Event(), []
    monitor = Thread(target=monitor_memory, args=(monitor_stop, gpu_samples), daemon=True) if stage == "qualification" else None
    if monitor:
        monitor.start()
    saved_now = 0
    try:
        with closing(connect_db(path, signature)) as db:
            existing = {key for key, in db.execute("SELECT question_id FROM events")}
            for row, case in rows:
                key = row["question_id"]
                if STOP or (limit is not None and saved_now >= limit):
                    break
                if key in existing:
                    continue
                event = {
                    "question_id": key, "model_id": model_id, "dataset": row["dataset"], "gold": row["gold"],
                    "request": make_request(row, config, model), "job_id": os.environ["SLURM_JOB_ID"],
                    "created_utc": time_utc(),
                }
                if case:
                    event["qualification_case"] = case
                # The durable reservation prevents an uncertain dispatch from being replayed after interruption.
                with db:
                    db.execute("INSERT INTO events VALUES (?, 'in_flight', ?)", (key, encode(event)))
                completed = inference(backend, event, log, config)
                with db:
                    db.execute("UPDATE events SET state='done', event=? WHERE question_id=?", (encode(completed), key))
                if saved_now == 0:
                    resident = backend.api("/api/ps")["models"]
                    if not any(record["digest"] == model["digest"] and record["size_vram"] > 0 for record in resident):
                        raise RuntimeError("GPU model residency is unverified")
                saved_now += 1
                if saved_now % 500 == 0 or (stage == "qualification" and saved_now == 1):
                    print(f"PROGRESS {model_id} saved_total={len(existing) + saved_now} elapsed_s={time.monotonic() - started:.1f}", flush=True)
    finally:
        if monitor:
            monitor_stop.set()
            monitor.join()
    if stage == "qualification":
        stats = qualification_report(path, rows, model_id, metadata, max(gpu_samples, default=None), signature, started)
        write_json(out / f"{model_id}.json", stats)
        print(encode({key: value for key, value in stats.items() if key != "ollama_metadata"}), flush=True)
        if stats["status"] != "passed":
            raise RuntimeError(f"Qualification failed for {model_id}")
    print(f"FINISH {stage} {model_id} saved_now={saved_now} elapsed_s={time.monotonic() - started:.1f}", flush=True)


def request_stop(signum, frame):
    del signum, frame
    global STOP
    STOP = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("qualification", "baseline"))
    parser.add_argument("model")
    parser.add_argument("server_log", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    execute(args.stage, args.model, args.server_log, args.limit)


if __name__ == "__main__":
    main()
