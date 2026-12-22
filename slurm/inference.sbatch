#!/usr/bin/env bash
# Submit from the project root. Arguments after the script name replace the default ones:
#   sbatch slurm/inference.sbatch                                      # classify the sample video
#   sbatch slurm/inference.sbatch --mode retrieve --query "a train" --video /data/clips
#
# Site-specific settings are given at submission, so this file needs no editing:
#   sbatch --account=ACCOUNT --partition=PARTITION --gres=gpu:a100:1 slurm/inference.sbatch
#SBATCH --job-name=vljepa-inference
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${VLJEPA_PROJECT_DIR:-$SLURM_SUBMIT_DIR}"

# Point these at shared storage if the project directory is small or read-only on compute nodes:
#   export VLJEPA_CHECKPOINT_DIR=/scratch/$USER/vljepa/checkpoints
#   export VLJEPA_OUTPUT_DIR=/scratch/$USER/vljepa/outputs
export HF_HUB_OFFLINE=1 UV_OFFLINE=1          # compute nodes usually have no internet
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

if [ $# -eq 0 ]; then
    set -- --mode classify --video examples/sample.mp4 --candidates "playing guitar" "playing basketball" "cooking" "a train arriving"
fi
# Slurm sets CUDA_VISIBLE_DEVICES to the allocated GPU; it is deliberately left untouched here.
srun uv run --frozen --no-sync python main.py --config "${VLJEPA_CONFIG:-configs/cluster.yaml}" "$@"
