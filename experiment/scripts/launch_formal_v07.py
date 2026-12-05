"""Print the Stage 1 Slurm commands for the reader to review and submit."""

import argparse
import shlex

from stage1 import frozen_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("qualification", "baseline", "formal"))
    parser.add_argument("--partition", choices=("students", "kama"), default="students")
    parser.add_argument("--gres", default="gpu:1")
    parser.add_argument("--time", default=None, help="Override the model- and stage-specific wall time")
    args = parser.parse_args()
    plan, _ = frozen_plan()
    script = "cluster/multiturn_formal_v07.sbatch"
    base = ["sbatch", f"--partition={args.partition}", f"--gres={args.gres}"]
    formal_time = {"qwen3_8b": "16:00:00", "llama31_8b": "13:00:00",
                   "ministral3_8b": "20:00:00", "granite33_8b": "16:00:00"}
    for model in plan["models"]:
        default_time = formal_time[model] if args.stage == "formal" else (
            "00:30:00" if args.stage == "qualification" else "24:00:00"
        )
        command = [*base, f"--time={args.time or default_time}", script, args.stage, model]
        if args.stage == "formal":
            for shard in plan["shards"]:
                print(shlex.join([*command, shard]))
        else:
            print(shlex.join(command))


if __name__ == "__main__":
    main()
