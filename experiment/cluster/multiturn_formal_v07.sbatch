#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@180

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from the experiment directory}"
case "${SLURM_JOB_PARTITION:?}" in kama|students) ;; *) exit 64 ;; esac
: "${CUDA_VISIBLE_DEVICES:?A GPU allocation is required}"
: "${OLLAMA_MODELS:?Set this to a private cache holding the four pinned models}"
: "${OLLAMA_BIN:=ollama}"
: "${PYTHON_BIN:=python}"
stage=${1:?qualification, baseline, or formal}
model=${2:?model key}
case "$stage" in
    qualification|baseline) test "$#" -eq 2 ;;
    formal) test "$#" -eq 3 ;;
    *) exit 64 ;;
esac
test -O "$OLLAMA_MODELS"

export OLLAMA_HOST=127.0.0.1:11435 OLLAMA_NO_CLOUD=1 OLLAMA_NOPRUNE=1
export OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_FLASH_ATTENTION=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export PYTHONDONTWRITEBYTECODE=1
exec 9>"$OLLAMA_MODELS/.stage1.lock"
flock -n 9 || { echo "An Ollama job already holds this model-cache lock"; exit 75; }

mkdir -p results/v07/logs
serverlog="results/v07/logs/$stage-ollama-$SLURM_JOB_ID.log"
nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv
worker_pid=
server_pid=
stop_requested=0
request_stop() {
    stop_requested=1
    if test -n "$worker_pid"; then
        kill -USR1 "$worker_pid" 2>/dev/null || true
    fi
}
cleanup() {
    if test -n "$server_pid"; then
        kill -TERM -- "-$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap request_stop USR1
trap 'request_stop; test -z "$worker_pid" || wait "$worker_pid"; exit 143' TERM INT
set -o noclobber
setsid "$OLLAMA_BIN" serve >"$serverlog" 2>&1 &
server_pid=$!
for attempt in $(seq 1 45); do
    kill -0 "$server_pid"
    if ss -H -lntp 'sport = :11435' | grep -Fq "pid=$server_pid," &&
       curl -fsS --max-time 1 http://127.0.0.1:11435/api/version; then
        break
    fi
    sleep 1
done
ss -H -lntp 'sport = :11435' | grep -Fq "pid=$server_pid,"
test "$stop_requested" -eq 0 || exit 75
if test "$stage" = formal; then
    "$PYTHON_BIN" -B -u -m src.multiturn_formal_v07 "$model" "$3" "$serverlog" &
else
    "$PYTHON_BIN" -B -u -m src.baseline_v07 "$stage" "$model" "$serverlog" &
fi
worker_pid=$!
while true; do
    status=0
    wait "$worker_pid" || status=$?
    kill -0 "$worker_pid" 2>/dev/null || break
done
exit "$status"
