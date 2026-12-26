#!/bin/bash
#SBATCH --job-name=demo-scale
#SBATCH --partition=gpu
#SBATCH --nodelist=node1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%x-%j.out
# What happens with larger inputs? The original and the fastest version, up to the memory limit of one GPU.
# Both encode the candidate texts on every pass.
# Runs on its own or at the same time as versions.sbatch. DCGM gave readings on node1 only, hence --nodelist.
# Submit from the project root:   sbatch slurm/scale.sbatch
# A short test of every step:     QUICK=1 sbatch slurm/scale.sbatch
# Continue a job that stopped:    RESUME=outputs/scale-JOBID sbatch slurm/scale.sbatch
# Without DCGM, on another node:  ALLOW_MISSING=1 sbatch --nodelist=node2 slurm/scale.sbatch

cd "$SLURM_SUBMIT_DIR"
BENCH=scale
source slurm/bench.sh
LOOP=10; [ -z "$QUICK" ] || LOOP=3

checks
first_start "fastest, texts encoded"
anchor "after the checks"

title "clip length, batch size and precision"
bench grid --seconds "$LOOP" || failed grid
anchor "after the grid"

title "precision and attention"
bench precision --seconds "$LOOP" || failed precision

title "number of candidate texts"
bench texts --seconds "$LOOP" || failed texts

title "without a break"
bench sustained || failed sustained

export NSIGHT_LIGHT=1
traces 8 32
[ -n "$QUICK" ] || traces 64 8
anchor "after the traces"

title "repeats of the smaller sizes"  # last, so that a time limit costs only these
bench grid --seconds "$LOOP" --rounds 3 || failed repeats
anchor "at the end"
finish
