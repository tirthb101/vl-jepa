#!/bin/bash
#SBATCH --job-name=demo-profile
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=slurm-%x-%j.out
# Submit from the project root:   sbatch profiling/profile.sbatch
# Only some parts:                sbatch --export=ALL,PARTS="sweep trace" profiling/profile.sbatch
# A part that fails is reported and the rest still runs.

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
PARTS=${PARTS:-"sweep trace nsys ncu"}
OUT=outputs/profile-$SLURM_JOB_ID
mkdir -p "$OUT"

module load cuda-12.8 2>/dev/null || true
export PATH=/usr/local/cuda-12.8/bin:$PATH
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
# nsys and ncu put lock files in the temp directory, which clash between users on a shared node.
export TMPDIR=$(mktemp -d "/tmp/demo-profile-$SLURM_JOB_ID-XXXX")
trap 'rm -rf "$TMPDIR"' EXIT

PY=${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python
RUN="$PY profiling/profile_run.py"
nvidia-smi -q > "$OUT/nvidia_smi.txt"
if ! $PY -c 'import torch; assert torch.cuda.is_available(); print("GPU:", torch.cuda.get_device_name())'; then
    echo "PyTorch cannot see the GPU, stopping."; exit 1
fi

FAILED=""
part() { case " $PARTS " in *" $1 "*) echo; echo "=== $1  $(date +%T)";; *) return 1;; esac; }
check() { [ "$1" -eq 0 ] || { FAILED="$FAILED $2"; echo "!!! $2 failed (exit $1)"; }; }

# 1. Time, memory, power and DCGM utilisation, over frames, batch size, texts, precision, attention.
if part sweep; then $RUN sweep --out "$OUT"; check $? sweep; fi

# 2. PyTorch profiler: kernels by stage, layer and block, plus the allocation history.
if part trace; then $RUN trace --out "$OUT"; check $? trace; fi

# 3. Nsight Systems: timeline of 10 steps.
if part nsys; then
    NSYS="nsys profile --trace=cuda,nvtx,osrt --capture-range=cudaProfilerApi --capture-range-end=stop -f true"
    $NSYS --cuda-memory-usage=true -o "$OUT/timeline" $RUN loop --iters 10 --out "$OUT"
    check $? nsys
    if [ -f "$OUT/timeline.nsys-rep" ]; then
        for R in cuda_gpu_kern_sum cuda_api_sum cuda_gpu_mem_time_sum cuda_gpu_mem_size_sum nvtx_gpu_proj_sum \
                 nvtx_kern_sum cuda_kern_exec_sum; do
            nsys stats -q -r $R -f csv -o "$OUT/nsys" "$OUT/timeline.nsys-rep" || echo "nsys report $R not available"
        done
        nsys analyze -q -r gpu_gaps,gpu_time_util,cuda_api_sync,cuda_memcpy_sync "$OUT/timeline.nsys-rep" \
            > "$OUT/nsys_analyze.txt" 2>&1 || true
    fi
    # Same timeline with sampled hardware metrics. Many clusters restrict these to administrators.
    if nsys profile --help 2>&1 | grep -q -- --gpu-metrics-devices; then
        $NSYS --gpu-metrics-devices=cuda-visible -o "$OUT/timeline_metrics" $RUN loop --iters 10 --out "$OUT" \
            || echo "nsys GPU metrics not permitted here; timeline.nsys-rep above is still complete"
    fi
fi

# 4. Nsight Compute: hardware counters for one block of each model.
if part ncu; then
    if command -v ncu >/dev/null; then
        ncu --profile-from-start off --set full -f -o "$OUT/counters" $RUN loop --region layer --out "$OUT" \
            > "$OUT/ncu.log" 2>&1
        STATUS=$?
        if grep -q ERR_NVGPUCTRPERM "$OUT/ncu.log"; then
            FAILED="$FAILED ncu"
            echo "!!! The cluster does not let users read GPU counters (ERR_NVGPUCTRPERM). An administrator has to allow it."
        else
            check $STATUS ncu; tail -5 "$OUT/ncu.log"
        fi
        if [ -f "$OUT/counters.ncu-rep" ]; then
            ncu --import "$OUT/counters.ncu-rep" --csv --page raw > "$OUT/ncu_raw.csv" || true
        fi
    else
        FAILED="$FAILED ncu"; echo "!!! ncu not found"
    fi
fi

echo; echo "=== report"
$RUN report --out "$OUT"
echo "files: $OUT"; ls -lh "$OUT"
[ -z "$FAILED" ] && echo "ALL PARTS FINISHED" || { echo "FAILED:$FAILED"; exit 1; }
