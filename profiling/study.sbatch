#!/bin/bash
#SBATCH --job-name=demo-study
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=1-5%1
#SBATCH --output=slurm-%x-%A-%a.out
# Submit from the project root:   sbatch profiling/study.sbatch
# Five separate tasks, one GPU at a time, all writing to outputs/study-<jobid>/:
#   1 fixes, 2 grid, 3-5 repeats. If one fails, the others still run.
# Only some:                      sbatch --array=1 profiling/study.sbatch
# Two GPUs at once:               sbatch --array=1-5%2 profiling/study.sbatch

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
OUT=outputs/study-$SLURM_ARRAY_JOB_ID
mkdir -p "$OUT"

export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TMPDIR=$(mktemp -d "/tmp/demo-study-$SLURM_JOB_ID-XXXX")  # also holds torch.compile's cache
trap 'rm -rf "$TMPDIR"' EXIT

PY=${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python
RUN="$PY profiling/study.py"
nvidia-smi -q > "$OUT/nvidia_smi-$SLURM_ARRAY_TASK_ID.txt"
if ! $PY -c 'import torch; assert torch.cuda.is_available(); print("GPU:", torch.cuda.get_device_name())'; then
    echo "PyTorch cannot see the GPU, stopping."; exit 1
fi

case $SLURM_ARRAY_TASK_ID in
    1) $RUN fixes --out "$OUT";;
    2) $RUN grid --seconds 10 --out "$OUT";;
    *) $RUN repeats --seed "$SLURM_ARRAY_TASK_ID" --out "$OUT";;
esac
STATUS=$?

echo; echo "=== report so far"
$RUN report --out "$OUT"
[ $STATUS -eq 0 ] && echo "TASK $SLURM_ARRAY_TASK_ID FINISHED" || echo "TASK $SLURM_ARRAY_TASK_ID FAILED (exit $STATUS)"
exit $STATUS
