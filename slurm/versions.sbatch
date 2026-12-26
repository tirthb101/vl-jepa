#!/bin/bash
#SBATCH --job-name=demo-versions
#SBATCH --partition=gpu
#SBATCH --nodelist=node1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=slurm-%x-%j.out
# How much does each speedup give, and why? Every version of the model on one GPU.
# Runs on its own or at the same time as scale.sbatch. DCGM gave readings on node1 only, hence --nodelist.
# Submit from the project root:   sbatch slurm/versions.sbatch
# A short test of every step:     QUICK=1 sbatch slurm/versions.sbatch
# Continue a job that stopped:    RESUME=outputs/versions-JOBID sbatch slurm/versions.sbatch
# Without DCGM, on another node:  ALLOW_MISSING=1 sbatch --nodelist=node2 slurm/versions.sbatch

cd "$SLURM_SUBMIT_DIR"
BENCH=versions
source slurm/bench.sh

checks
for V in original tables texts compile compile+graphs tables+compile tables+texts tables+texts+compile \
         "fastest, texts encoded" "fastest, texts cached"; do
    first_start "$V"
done
anchor "after the checks"

title "speed and hardware use"
if [ -n "$QUICK" ]; then bench speed --seconds 3 --rounds 1; else bench speed; fi || failed speed
anchor "after speed"

title "score check"
bench scores || failed scores

traces 8 1  # with a detailed version of each trace, for looking at
export NSIGHT_LIGHT=1
if [ -z "$QUICK" ]; then traces 8 8; traces 32 1; traces 64 1; fi

title "weights and operation counts"
if [ ! -f "$OUT/weights/finished" ]; then
    $PY profiling/profile_run.py sweep --quick --out "$OUT/weights" && $PY profiling/profile_run.py report --out "$OUT/weights" >/dev/null \
        && touch "$OUT/weights/finished" || failed weights
fi
anchor "at the end"
finish
