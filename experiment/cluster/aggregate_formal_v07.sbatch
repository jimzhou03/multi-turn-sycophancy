#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from the experiment directory}"
exec "${PYTHON_BIN:-python}" -B -m scripts.summarize_formal_v07
