#!/bin/bash
#SBATCH --job-name=demo-nsight
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:15:00
#SBATCH --output=slurm-%x-%j.out
# Nsight Systems on the original and the sped-up model, one after the other on the same GPU.
# Writes light traces, which the results come from, and detailed ones (NAME-detailed.nsys-rep) for looking at.
# Submit from the project root:   sbatch slurm/nsight.sbatch
# Another input size:             sbatch slurm/nsight.sbatch --frames 32 --batch 1

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
OUT=${NSIGHT_OUT:-outputs/nsight-$SLURM_JOB_ID}  # set by bench.sh
mkdir -p "$OUT"

module load cuda-12.8 2>/dev/null || true
export PATH=/usr/local/cuda-12.8/bin:$PATH
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TMPDIR=$(mktemp -d "/tmp/demo-nsight-$SLURM_JOB_ID-XXXX")  # nsys lock files and torch.compile's cache
trap 'rm -rf "$TMPDIR"' EXIT

PY=${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python
nvidia-smi -q > "$OUT/nvidia_smi.txt"
command -v nsys >/dev/null || { echo "nsys not found, stopping."; exit 1; }
nsys --version
if ! $PY -c 'import torch; assert torch.cuda.is_available(); print("GPU:", torch.cuda.get_device_name())'; then
    echo "PyTorch cannot see the GPU, stopping."; exit 1
fi

FAILED=""
alone() {  # the true time, without Nsight
    echo; echo "=== $1, without Nsight  $(date +%T)"
    $PY profiling/nsight.py loop --run "$1" --alone --out "$OUT" "${@:2}" || FAILED="$FAILED $1-alone"
}
trace() {  # name, how to trace CUDA graphs (graph: as one block, node: every kernel), other arguments
    echo; echo "=== $1, with Nsight  $(date +%T)"
    # Traces from the start of the program, so that nsys also sees the CUDA graphs being recorded.
    nsys profile --trace=cuda,nvtx --cuda-graph-trace="$2" --wait=primary -f true -o "$OUT/$1" \
        $PY profiling/nsight.py loop --run "$1" --out "$OUT" "${@:3}" || FAILED="$FAILED $1"
    nsys export --type=sqlite -f true -o "$OUT/$1.sqlite" "$OUT/$1.nsys-rep" || FAILED="$FAILED $1-export"
}
detailed() {  # like trace, with layer labels, system calls, memory use and video decoding, and only the measured steps
    local RANGE
    for RANGE in "--capture-range=cudaProfilerApi --capture-range-end=stop" ""; do
        echo; echo "=== $1, detailed  $(date +%T)"
        nsys profile --trace=cuda,nvtx,osrt --cuda-memory-usage=true --cuda-graph-trace="$2" --wait=primary $RANGE \
            -f true -o "$OUT/$1-detailed" \
            $PY profiling/nsight.py loop --run "$1" --detailed --iters 10 --out "$OUT" "${@:3}"
        nsys export --type=sqlite -f true -o "$OUT/$1-detailed.sqlite" "$OUT/$1-detailed.nsys-rep"
        $PY profiling/nsight.py check --run "$1" --out "$OUT" && return
        [ -n "$RANGE" ] && echo "Recording again from the start of the program."
    done
    FAILED="$FAILED $1-detailed"
}

GRAPHS="original fast-graphs"; KERNELS=fast-kernels
# The bench jobs study the sped-up model with the texts encoded on every pass, and also without CUDA graphs.
[ -n "${NSIGHT_OUT:-}" ] && { GRAPHS="original compiled encoded-graphs"; KERNELS=encoded-kernels; }
for RUN in $GRAPHS; do alone "$RUN" "$@"; done
for RUN in $GRAPHS; do trace "$RUN" graph "$@"; done
trace "$KERNELS" node "$@"
if [ -z "${NSIGHT_LIGHT:-}" ]; then
    for RUN in $GRAPHS; do detailed "$RUN" graph "$@"; done
    detailed "$KERNELS" node "$@"
fi

echo; echo "=== report"
$PY profiling/nsight.py report --out "$OUT" || FAILED="$FAILED report"
if [ -n "${NSIGHT_OUT:-}" ]; then ls -lh "$OUT"; else tar -czf "$OUT.tar.gz" -C outputs "nsight-$SLURM_JOB_ID" && ls -lh "$OUT" "$OUT.tar.gz"; fi
[ -z "$FAILED" ] && echo "ALL PARTS FINISHED" || { echo "FAILED:$FAILED"; exit 1; }
