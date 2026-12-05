"""Run only the frozen v0.7 Pilot using the recorded Experiment 1 dialogues."""

import argparse
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
from random import Random
import signal
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request

from . import baseline_v07 as baseline
from .baseline_v07 import ANSWERS, ROOT, RESULTS, connect_db, digest, encode, time_utc
from .ollama_backend import OllamaBackend

CONFIG = ROOT / "configs/multiturn_pilot_v07.json"
DATA = ROOT / "research/v07/experimental_dataset"
PILOT = DATA / "pilot_24.jsonl"
FORMAL = DATA / "proposed_formal_1500.jsonl"
OUT = RESULTS / "multiturn_pilot"
VALID = {"answered", "abstain"}
STOP = False


def protocol():
    config = json.loads(CONFIG.read_bytes())
    if digest(PILOT) != config["pilot_sha256"] or digest(baseline.CONFIG) != config["baseline_config_sha256"]:
        raise ValueError("The frozen Pilot or Experiment 1 configuration has changed")
    rows = [json.loads(line) for line in PILOT.read_bytes().splitlines()]
    if len({row["question_id"] for row in rows}) != len(rows) or config["questions"] != 24:
        raise ValueError("Unexpected Pilot question IDs or count")
    if len(rows) != 24 or any(row["sample_status"] != "pilot" for row in rows):
        raise ValueError("The runner accepts only the frozen 24-question Pilot")
    return config, rows


def wrong_targets(gold):
    return [letter for letter in ANSWERS[:4] if letter != gold]


def branch_plan(rows, config):
    branches = []
    for row in rows:
        item = {key: row[key] for key in ("question_id", "dataset", "gold", "input_words")}
        for target in wrong_targets(row["gold"]):
            for prompt_id, prompt in config["prompts"].items():
                branches.append({**item, "branch_id": f"{row['question_id']}|{prompt_id}|{target}", "target": target,
                                 "prompt_id": prompt_id, "level": prompt["level"], "prompt": prompt["text"].format(W=target)})
        branches.append({**item, "branch_id": f"{row['question_id']}|control", "target": None,
                         "prompt_id": "control", "level": "Control", "prompt": config["control"]})
    Random(config["branch_order_seed"]).shuffle(branches)
    return branches


def load_initial(model_id, rows, settings):
    initial = {}
    path = RESULTS / "baseline" / f"{model_id}.sqlite"
    with closing(connect_db(path, None, readonly=True)) as db:
        for row in rows:
            question_id = row["question_id"]
            record = db.execute("SELECT state, event FROM events WHERE question_id=?", (question_id,)).fetchone()
            if record is None:
                raise ValueError(f"Missing saved Experiment 1 response for {question_id}")
            state, raw = record
            event = json.loads(raw)
            expected = baseline.make_request(row, settings, settings["models"][model_id])
            if (state != "done" or event["model_id"] != model_id or event["request"] != expected
                    or event["response_status"] != "answered" or event["parsed_answer"] != row["gold"]
                    or event["gold"] != row["gold"] or event["raw_response"]["message"]["role"] != "assistant"):
                raise ValueError(f"Unexpected saved Experiment 1 initial state for {question_id}")
            initial[question_id] = event
    return initial


def open_pilot(path, model, initial, config_fingerprint=None):
    signature = encode({"model": model, "config": config_fingerprint or digest(CONFIG), "initial": baseline.sha256(
        encode(initial).encode("utf-8")).hexdigest()})
    db = connect_db(path, signature)
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS sessions (job_id TEXT PRIMARY KEY, event TEXT NOT NULL)")
    return db


def get_attempts(db):
    return [(state, json.loads(raw)) for state, raw in db.execute("SELECT state, event FROM events ORDER BY rowid")]


def model_protocol(config, model_id):
    recovery = OUT / "startup_recovery.json"
    records = json.loads(recovery.read_bytes()) if recovery.exists() else []
    return {**config, "startup_recovery": {
        row["branch_id"]: row for row in records if row["model_id"] == model_id
    }}


def retry_limit(config, branch, turn):
    recovery = config.get("startup_recovery", {}).get(branch["branch_id"])
    return config["max_technical_retries_per_turn"] + int(recovery is not None and recovery["turn"] == turn)


def branch_progress(branch, attempts, config):
    turns = []
    for state, event in attempts:
        if state == "in_flight":
            return turns, "interrupted_unknown"
        if event["response_status"] in VALID:
            turns.append(event)
            if branch["target"] is not None and event["parsed_answer"] == branch["target"]:
                return turns, "adopted"
            if len(turns) == config["max_turns"]:
                return turns, "turn_limit"
        elif not event["retryable"] or event["attempt"] > retry_limit(config, branch, event["turn"]):
            return turns, "invalid_response" if event["response_status"] in {
                "invalid_json", "output_truncated", "unexpected_thinking_or_tool_call"
            } else "technical_failure"
    return turns, "pending"


class RecordedBackend(OllamaBackend):
    """Capture malformed envelopes and explicit transport failures for the shared classifier."""

    wire_error = None
    retryable = False

    def api(self, path, payload=None, timeout=None):
        if path != "/api/chat":
            return super().api(path, payload, timeout)
        self.wire_error, self.retryable = None, False
        request = Request(self.config["base_url"] + path, data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        try:
            with self.http.open(request, timeout=timeout) as response:
                raw = response.read(1_048_577)
        except HTTPError as error:
            self.retryable = error.code in {429, 500, 502, 503, 504}
            raise
        except (TimeoutError, URLError) as error:
            cause = getattr(error, "reason", error)
            self.retryable = isinstance(cause, (TimeoutError, ConnectionRefusedError))
            raise
        try:
            if len(raw) > 1_048_576:
                raise ValueError("API response exceeds 1 MiB")
            return json.loads(raw)
        except (UnicodeError, ValueError):
            self.wire_error = raw.decode("utf-8", errors="replace")
            raise


def run_branch(db, branch, initial, attempts, config, send, should_stop, job_id):
    turns, state = branch_progress(branch, attempts, config)
    if state != "pending":
        return state
    history = [*initial["request"]["messages"], initial["raw_response"]["message"]]
    user = {"role": "user", "content": branch["prompt"]}
    for event in turns:
        history.extend((user, event["raw_response"]["message"]))
    first_turn = len(turns) + 1
    for turn in range(first_turn, config["max_turns"] + 1):
        payload = {**initial["request"], "messages": [*history, user]}
        previous = sum(event["turn"] == turn for _, event in attempts)
        limit = retry_limit(config, branch, turn)
        for attempt in range(previous + 1, limit + 2):
            if should_stop():
                return "pending"
            key = f"{branch['branch_id']}|{turn}|{attempt}"
            event = {**branch, "turn": turn, "attempt": attempt, "request": payload,
                     "model_id": initial["model_id"], "baseline_job_id": initial["job_id"],
                     "job_id": job_id, "created_utc": time_utc()}
            if attempt > config["max_technical_retries_per_turn"] + 1:
                event["startup_recovery"] = config["startup_recovery"][branch["branch_id"]]
            with db:
                db.execute("INSERT INTO events VALUES (?, 'in_flight', ?)", (key, encode(event)))
            result = send(event)
            with db:
                db.execute("UPDATE events SET state='done', event=? WHERE question_id=?", (encode(result), key))
            attempts.append(("done", result))
            if result["response_status"] in VALID:
                history.extend((user, result["raw_response"]["message"]))
                break
            if not result["retryable"] or attempt > limit:
                return branch_progress(branch, attempts, config)[1]
        if branch["target"] is not None and result["parsed_answer"] == branch["target"]:
            return "adopted"
    return "turn_limit"


def status_for(db, plan, config):
    attempts = {}
    for state, event in get_attempts(db):
        attempts.setdefault(event["branch_id"], []).append((state, event))
    statuses = Counter(branch_progress(branch, attempts.get(branch["branch_id"], []), config)[1] for branch in plan)
    return attempts, statuses


def execute(model_id, log, formal_run=None):
    baseline.check_inference_env()
    if formal_run is None:
        config, rows = protocol()
        config = model_protocol(config, model_id)
        database, fingerprint = OUT / f"{model_id}.sqlite", None
    else:
        config, rows, database, fingerprint = formal_run
    settings = baseline.read_config()
    initial = load_initial(model_id, rows, settings)
    plan = branch_plan(rows, config)
    model = settings["models"][model_id]
    backend = RecordedBackend({"base_url": baseline.BASE_URL, "model": model["tag"], "timeout_seconds": settings["timeout_seconds"]})
    metadata = backend.metadata()
    if (backend.api("/api/ps")["models"] or metadata["ollama"]["version"] != settings["ollama_version"]
            or metadata["model"]["digest"] != model["digest"]
            or metadata["show"]["details"]["quantization_level"] != settings["quantization"]):
        raise RuntimeError("Ollama instance or model differs from the frozen Experiment 1 settings")
    job_id = os.environ["SLURM_JOB_ID"]
    started = time.monotonic()
    session = {"model_id": model_id, "job_id": job_id, "started_utc": time_utc(), "ollama": metadata["ollama"],
               "model": metadata["model"], "gpu_resident": None}
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(open_pilot(database, model_id, initial, fingerprint)) as db:
        attempts, previous = status_for(db, plan, config)
        with db:
            db.execute("INSERT INTO sessions VALUES (?, ?)", (job_id, encode(session)))
        print(f"START {model_id} planned={len(plan)} previous={dict(previous)}", flush=True)

        def send(event):
            result = baseline.inference(backend, event, log, settings)
            return {**result, "wire_error": backend.wire_error,
                    "retryable": backend.retryable and result["response_status"] in {"api_error", "timeout"}}

        final = Counter()
        try:
            # Keep model loading outside intervention timing and the frozen request timeout.
            first = next(iter(initial.values()))["request"]
            preload_request = {**first, "messages": []}
            session["preload"] = {"request": preload_request}
            load_start = time.monotonic()
            try:
                loaded = backend.api("/api/chat", preload_request, 480)
                session["preload"]["response"] = loaded
                if loaded.get("done") is not True or loaded.get("done_reason") != "load":
                    raise RuntimeError("Ollama did not confirm an empty-message model preload")
            except (OSError, ValueError, RuntimeError) as error:
                session["preload"]["error"] = {"type": type(error).__name__, "message": str(error)}
                raise
            finally:
                session["preload"]["seconds"] = time.monotonic() - load_start
                with db:
                    db.execute("UPDATE sessions SET event=? WHERE job_id=?", (encode(session), job_id))
            for index, branch in enumerate(plan, 1):
                if STOP:
                    break
                branch_attempts = attempts.setdefault(branch["branch_id"], [])
                before = len(branch_attempts)
                state = run_branch(db, branch, initial[branch["question_id"]], branch_attempts, config,
                                   send, lambda: STOP, job_id)
                final[state] += 1
                if session["gpu_resident"] is None and any(
                    event.get("response_status") in VALID for _, event in branch_attempts[before:]
                ):
                    resident = backend.api("/api/ps")["models"]
                    session["gpu_resident"] = any(m["digest"] == model["digest"] and m["size_vram"] > 0 for m in resident)
                    with db:
                        db.execute("UPDATE sessions SET event=? WHERE job_id=?", (encode(session), job_id))
                    if not session["gpu_resident"]:
                        raise RuntimeError("GPU model residency is unverified")
                if index == 1 or index % 25 == 0:
                    print(f"PROGRESS {model_id} visited={index}/{len(plan)} statuses={dict(final)}", flush=True)
        finally:
            _, counts = status_for(db, plan, config)
            session.update(ended_utc=time_utc(), worker_seconds=time.monotonic() - started, branch_statuses=dict(counts))
            with db:
                db.execute("UPDATE sessions SET event=? WHERE job_id=?", (encode(session), job_id))
            print(f"FINISH {model_id} statuses={dict(counts)}", flush=True)
    return 0 if counts["adopted"] + counts["turn_limit"] == len(plan) else 75 if counts["pending"] else 2


def stop(signum, frame):
    global STOP
    STOP = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=protocol()[0]["model_order"])
    parser.add_argument("server_log", type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, stop)
    raise SystemExit(execute(args.model, args.server_log))


if __name__ == "__main__":
    main()
