# Shared by versions.sbatch and scale.sbatch, which source it. Not a job of its own.
# Sets up OUT, checks the node and the GPU readings, and defines the steps.

set -uo pipefail
OUT=${RESUME:-outputs/$BENCH-$SLURM_JOB_ID}
OUT=${OUT%/}
[ -z "${RESUME:-}" ] || [ -d "$OUT" ] || { echo "RESUME: no such folder: $OUT"; exit 1; }
mkdir -p "$OUT"
[ "$(cat "$OUT/bench" 2>/dev/null || echo "$BENCH")" = "$BENCH" ] || { echo "RESUME: $OUT belongs to the other job"; exit 1; }
echo "$BENCH" > "$OUT/bench"

module load cuda-12.8 2>/dev/null || true
export PATH=/usr/local/cuda-12.8/bin:$PATH
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TMPDIR=$(mktemp -d "/tmp/demo-$BENCH-$SLURM_JOB_ID-XXXX")  # nsys lock files and torch.compile's cache
trap 'rm -rf "$TMPDIR"' EXIT

PY=${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python
QUICK=${QUICK:-}
ANCHOR_SECONDS=20; [ -z "$QUICK" ] || ANCHOR_SECONDS=3
FAILED=""
bench() { $PY profiling/bench.py "$1" --out "$OUT" ${QUICK:+--quick} "${@:2}"; }
title() { echo; echo "=== $1  $(date +%T)"; }
stop() { echo "!!! $1"; exit 1; }
failed() { FAILED="$FAILED $1"; echo "!!! $1 had failures, going on"; }
anchor() { bench anchor --label "$1" --seconds "$ANCHOR_SECONDS" || failed anchor; }

first_start() {  # the first clip of one version; with torch.compile, once with an empty cache and once with a filled one
    local CACHE; CACHE=$(mktemp -d "$TMPDIR/start-XXXX")
    TMPDIR=$CACHE bench start --version "$1" --cache empty || stop "the version '$1' does not run"
    case $1 in *compile*|fastest*)
        TMPDIR=$CACHE bench start --version "$1" --cache filled || stop "the version '$1' does not run";;
    esac
}

traces() {  # frames, batch: Nsight Systems, then PyTorch's profiler for kernels and memory by layer
    local AT="$1-frames-batch-$2" SIZE="--frames $1 --batch $2"
    title "traces at $1 frames, batch $2"
    if [ ! -f "$OUT/nsight/$AT/finished" ] || [ ! -f "$OUT/nsight/$AT/encoded-kernels.json" ]; then
        rm -f "$OUT/nsight/$AT/finished"
        NSIGHT_OUT="$OUT/nsight/$AT" bash slurm/nsight.sbatch $SIZE && touch "$OUT/nsight/$AT/finished" || failed "nsight-$AT"
    fi
    if [ ! -f "$OUT/kernels/$AT/finished" ]; then
        $PY profiling/profile_run.py trace --out "$OUT/kernels/$AT" $SIZE \
            && $PY profiling/profile_run.py report --out "$OUT/kernels/$AT" >/dev/null \
            && touch "$OUT/kernels/$AT/finished" || failed "kernels-$AT"
    fi
}

checks() {
    title "checks"
    {
        echo "job $SLURM_JOB_ID on $(hostname), $(date)"
        echo "code: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
        git status --short --untracked-files=no 2>/dev/null
        nvidia-smi -q
        echo "programs on the GPU at the start:"; nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
    } >> "$OUT/setup.txt" 2>&1
    command -v nsys >/dev/null || stop "nsys not found"
    [ -f examples/sample.mp4 ] || stop "examples/sample.mp4 not found"
    $PY -c 'import torch; assert torch.cuda.is_available(); print("GPU:", torch.cuda.get_device_name())' || stop "PyTorch cannot see the GPU"
    bench check ${ALLOW_MISSING:+--allow-missing} || stop "GPU readings are missing"
}

finish() {
    title "report"
    bench report || failed report
    # Without the .sqlite copies of the traces, which are large. nsys export makes them again from the .nsys-rep files.
    tar --exclude='*.sqlite' -czf "$OUT.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")" && ls -lh "$OUT" "$OUT.tar.gz"
    [ -z "$FAILED" ] && { echo "ALL STEPS FINISHED"; exit 0; }
    echo "FAILED:$FAILED"
    echo "To try only those again: RESUME=$OUT sbatch slurm/$BENCH.sbatch"
    exit 1
}
