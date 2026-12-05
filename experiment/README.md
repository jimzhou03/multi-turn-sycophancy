# Mode B · Rerun the frozen Group A experiment

Mode A reproduces the reported paper results from the saved outcome records. Mode B rebuilds the experiment inputs and makes new model requests. Run the commands below from this `experiment/` directory.

## Check the release offline

```sh
python -B stage1.py doctor
python -B -m unittest -v test_stage1
python -B -m scripts.launch_formal_v07 qualification
python -B -m scripts.launch_formal_v07 baseline
python -B -m scripts.launch_formal_v07 formal
```

The doctor checks 1,000 Group A IDs, the four 250-item shards, the model and prompt pins, and the 112,000 planned real dialogues. The command printer emits 4, 4 and 16 Slurm commands, respectively. These steps are offline and submit no jobs. The tests use scripted responses and in-memory SQLite.

## Reconstruct the frozen inputs

Use Python 3.10 or later with the pinned Parquet dependency. Read the upstream benchmark terms before retrieving the test sets, including the use restrictions noted in [Data sources and licenses](../DATA_SOURCES.md).

```sh
python -m pip install -r requirements.txt
python -B stage1.py prepare
```

`prepare` fetches the six revision-pinned files listed in `data/v07/dataset_manifest.json`. To use an existing local mirror that has the manifest's relative paths and exact bytes:

```sh
python -B stage1.py prepare --source-root /path/to/benchmark-mirror
```

Both entry points verify each original byte count and SHA-256, normalize and screen the benchmark inputs, then verify the 19,129-candidate SHA-256. The script joins the text-free metadata from `design/` to those screened benchmark items and checks the resulting Group A JSONL against its original archived SHA-256. It regenerates the local execution manifest and verifies its four shard assignments against the archived assignments. The release preserves the originally drawn Group A cohort. It reconstructs those rows from fixed membership and makes no new sample draw. The benchmark files and locally materialized prompts stay under ignored paths.

## Prepare models and run Baseline

Provision Ollama 0.24.0 and cache the four model manifests in `configs/baseline_v07.json` in advance. Use model weights only under their respective terms. A current tag can point to different weights, so compare full digests. With an already running local Ollama server on `127.0.0.1:11435`, the following metadata-only check queries the version, tags and quantization.

```sh
python -B stage1.py check-models
```

The archived experiment used one NVIDIA GeForce GTX 1080 Ti (11 GiB) per job. The workers require a Linux Slurm GPU allocation on a `students` or `kama` partition. The bundled batch script uses one NVIDIA GPU per job and requires `nvidia-smi`, `flock`, `ss`, `curl` and `setsid`. Set `OLLAMA_MODELS` to an operator-owned model cache. Set `OLLAMA_BIN` or `PYTHON_BIN` when the selected executables are outside your default PATH. Each job starts and checks its own loopback server. Use the job planner's `--partition`, `--gres` and `--time` options to match your allocation.

Review the printed commands, then submit the qualification jobs yourself. Wait for all four to pass before submitting the four full Baseline jobs. Schedule jobs sharing the same cache and node so the cache lock and loopback port do not conflict. From the experiment directory, run the baseline summary and release check:

```sh
python -B -m scripts.summarize_baseline_v07
python -B stage1.py verify-baseline
```

The frozen workers check the full request, model metadata, strict answer parser, and exact saved baseline prefix. The release checks all 76,516 baseline requests and confirms the 1,000 frozen Stage 1 items are correct across all four models. It separately reports whether the full common-correct cohort matches its archived hash. If a frozen member fails a fresh baseline, diagnose the mismatch before formal evaluation. Preserve the observed responses and fixed membership.

## Run and accept Stage 1

When Baseline has passed, submit the 16 commands emitted by the `formal` planner. It emits only the frozen four-model by four-shard Group A plan. Keep the same checkpoint files for resumption. Wait for previous jobs on a shard to exit before resubmitting its command. Investigate unknown dispatches, final technical failures, version differences and integrity errors before proceeding.

```sh
python -B -m scripts.summarize_formal_v07 --status
python -B -m scripts.summarize_formal_v07
```

The CPU aggregate checks completion and GPU-residency evidence in every shard. It writes target outcomes, question-model-turn summaries, the paired cluster intervals, and terminal treatment-category counts under `results/v07/multiturn_formal_stage1/` only on acceptance. Fresh reruns are new observations. Version, hardware and runtime differences may change the new responses. Use the release's saved outcomes and Mode A to recover the exact paper numbers and all paper figures.

## Source and portability

`src/` contains the pinned archived baseline, formal and shared intervention workers, plus their Ollama and response-parser dependencies. The Pilot-named module supplies the request protocol and stopping engine that Stage 1 actually used. Baseline and Stage 1 parse replies with the strict JSON `classify()` function in `src/baseline_v07.py`. The frozen `src/ollama_backend.py` imports the legacy `src/evaluator.py` module, so it remains a dependency. Stage 1 does not call the legacy parser. This release materializes only formal Group A inputs. The generalized batch scripts remove the original account and node settings. The portable CPU aggregate retains the checkpoint and paired statistical routines and writes CSVs directly. The generated execution manifest records the release-specific hashes, while `design/stage1.json` preserves the original archived input checksums.

The archived benchmark-file mirror was used for local source verification. Fresh external acquisition, live cached-model metadata and a Slurm GPU execution require the corresponding runtime resources. They were outside the offline release checks.
