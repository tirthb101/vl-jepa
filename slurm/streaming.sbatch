#!/usr/bin/env bash
# Submit from the project root. Arguments after the script name replace the default ones:
#   sbatch slurm/streaming.sbatch                                      # the sample video
#   sbatch slurm/streaming.sbatch --video /data/long.mp4 --candidates @labels.txt
#
# Site-specific settings are given at submission, so this file needs no editing:
#   sbatch --account=ACCOUNT --partition=PARTITION --gres=gpu:a100:1 slurm/streaming.sbatch
#SBATCH --job-name=vljepa-streaming
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${VLJEPA_PROJECT_DIR:-$SLURM_SUBMIT_DIR}"

# Point these at shared storage if the project directory is small or read-only on compute nodes:
#   export VLJEPA_CHECKPOINT_DIR=/scratch/$USER/vljepa/checkpoints
#   export VLJEPA_OUTPUT_DIR=/scratch/$USER/vljepa/outputs
export HF_HUB_OFFLINE=1 UV_OFFLINE=1          # compute nodes usually have no internet
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

if [ $# -eq 0 ]; then
    set -- --video examples/sample.mp4 --candidates "playing guitar" "playing basketball" "cooking" "a train arriving"
fi
# Slurm sets CUDA_VISIBLE_DEVICES to the allocated GPU; it is deliberately left untouched here.
srun uv run --frozen --no-sync python main.py --config "${VLJEPA_CONFIG:-configs/cluster.yaml}" --mode streaming --selective-decoding "$@"
