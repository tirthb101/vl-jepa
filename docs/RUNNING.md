# Running the pipeline

[On your own machine](#on-your-own-machine) · [On a Slurm cluster](#on-a-slurm-cluster) ·
[All options](#all-options) · [Troubleshooting](#troubleshooting)

The code is identical in both places. Only the config file and environment variables differ.

| | Local | Slurm |
|---|---|---|
| Config | `configs/local.yaml` | `configs/cluster.yaml` |
| Frames per clip | 4 | 8, as the checkpoint was trained |
| Start with | `uv run python main.py ...` | `sbatch slurm/inference.sbatch` |
| Downloads | any time | once, on a login node |

## On your own machine

**You need** Linux, [uv](https://docs.astral.sh/uv/getting-started/installation/), about 12 GB of free disk
(environment 6 GB, weights 3.5 GB, the rest for temporary files), and ideally an NVIDIA GPU with 4 GB or more whose
driver supports CUDA 13.2 (`nvidia-smi` shows this at the top right). Without a GPU everything runs on the CPU, slowly.

### 1. Install

```bash
git clone <repository-url> vl-jepa && cd vl-jepa
scripts/setup.sh --allow-mirrors
```

This installs Python 3.12 and all packages, downloads weights and sample clips, and prints what is available.

Without `--allow-mirrors`, the Llama and EmbeddingGemma tokenizers come from their official, gated repositories. For
that, accept the licenses for [Llama 3.2](https://huggingface.co/meta-llama/Llama-3.2-1B) and
[EmbeddingGemma](https://huggingface.co/google/embeddinggemma-300m), run `uv run hf auth login`, then
`scripts/setup.sh`.

### 2. Check

```bash
uv run python main.py --mode status                                        # which weights and tasks are available
uv run python main.py --mode validate --architecture-validation --debug    # run every stage, print shapes
uv run pytest                                                              # full test suite, about a minute
```

### 3. Run

`--config configs/local.yaml` is the default and can be left out.

```bash
# Which label fits this video best?
uv run python main.py --mode classify --video examples/guitar.mp4 \
    --candidates "playing guitar" "playing basketball" "cooking" "a train arriving"

# Same for an image
uv run python main.py --mode classify --image examples/sample.jpg --candidates "playing guitar" "cooking"

# Which video matches this description? Accepts files and folders.
uv run python main.py --mode retrieve --query "a train arrives at a station" --video examples/

# Label a long video as it plays, only when the scene changes
uv run python main.py --mode streaming --video examples/sample.mp4 --selective-decoding \
    --candidates "playing guitar" "playing basketball" "cooking" "a train arriving"

# Save raw features or embeddings (.safetensors) for your own code
uv run python main.py --mode video-features --video examples/train.mp4
uv run python main.py --mode image-features --image examples/sample.jpg
uv run python main.py --mode embed --video examples/train.mp4 --query "What is happening?"
```

Captioning and VQA have no trained weights. They refuse to run unless you ask for a structural test with
`--architecture-validation`, whose output is meaningless by design:

```bash
uv run python main.py --mode caption --video examples/sample.mp4 --architecture-validation
uv run python main.py --mode vqa --video examples/sample.mp4 --query "What is the person doing?" --architecture-validation
```

Results are printed and saved as JSON in `outputs/`.

## On a Slurm cluster

```mermaid
flowchart LR
    subgraph login["Login node: internet, no GPU"]
        a["clone"] --> b["scripts/setup.sh"]
    end
    subgraph shared["Shared storage"]
        c[("checkpoints")]
        o[("outputs")]
    end
    subgraph compute["Compute node: GPU, usually no internet"]
        j["sbatch job<br/>main.py, offline"]
    end
    b --> c --> j --> o
    login -->|"sbatch"| compute
```

> `slurm/inference.sbatch` has run on an NVIDIA L40S cluster. `slurm/streaming.sbatch` was tested without a scheduler. On your
> first run, check the log file for site-specific problems.

### 1. Install, once, on a login node

```bash
git clone <repository-url> vl-jepa && cd vl-jepa

export VLJEPA_CHECKPOINT_DIR=/scratch/$USER/vljepa/checkpoints
export VLJEPA_OUTPUT_DIR=/scratch/$USER/vljepa/outputs
scripts/setup.sh --allow-mirrors
```

Put the two `export` lines in your `~/.bashrc`, so that later jobs see them too: `sbatch` passes on your environment. If your
home directory has a small quota, also set `UV_CACHE_DIR` to scratch before installing. Project and checkpoint
directories must be visible from the compute nodes.

If the cluster's driver is older than CUDA 13.2, first change `cu132` in `pyproject.toml` to a build it supports, then
run `uv lock`. For example, driver 570 works with `cu128`.

### 2. Submit

Run from the project directory. Account, partition and GPU type are given on the command line, so the scripts need no
editing.

```bash
# default: classify the sample video
sbatch --account=ACCOUNT --partition=PARTITION slurm/inference.sbatch

# a specific GPU, and your own task: arguments after the script name go to main.py
sbatch --account=ACCOUNT --partition=PARTITION --gres=gpu:a100:1 \
    slurm/inference.sbatch --mode retrieve --query "a person opens a door" --video /data/clips --top-k 10

# streaming with selective decoding; labels.txt has one label per line
sbatch --account=ACCOUNT --partition=PARTITION --time=08:00:00 \
    slurm/streaming.sbatch --video /data/long.mp4 --candidates @labels.txt
```

### 3. Follow

```bash
squeue --me
tail -f slurm-demo-inference-JOBID.out
ls $VLJEPA_OUTPUT_DIR
```

### Many videos

One job per video, as an array of at most 4 at a time:

```bash
ls /data/clips/*.mp4 > videos.txt
sbatch --account=ACCOUNT --partition=PARTITION --array=1-$(wc -l < videos.txt)%4 --wrap '
  V=$(sed -n "${SLURM_ARRAY_TASK_ID}p" videos.txt)
  bash slurm/streaming.sbatch --video "$V" --candidates @labels.txt \
    --output "${VLJEPA_OUTPUT_DIR:-outputs}/$(basename "$V" .mp4).json"' --gres=gpu:1 --mem=16G --cpus-per-task=4
```

### Profile it

| Job | Measures | Writes to |
|---|---|---|
| `sbatch slurm/profile.sbatch` | time, memory and power per stage; every GPU kernel; an Nsight Systems timeline | `outputs/profile-JOBID/report.md` |
| `sbatch slurm/study.sbatch` | clip length, batch size and precision; each speedup alone and combined; repeats | `outputs/study-JOBID/study.md` |
| `sbatch slurm/nsight.sbatch` | the original against the fastest version, traced with Nsight Systems; `*-detailed.nsys-rep` adds layer labels, for viewing only | `outputs/nsight-JOBID/nsight.md` |

To measure everything in one organized set, submit these two. They can run at the same time, each on its own GPU:

| Job | Question | Time on an L40S | Writes to |
|---|---|---|---|
| `sbatch slurm/versions.sbatch` | How much does each speedup give, and why? Every version at four input sizes: time, DCGM, power, Nsight traces, kernels, label ranking | about 3.5 h | `outputs/versions-JOBID/bench.md` |
| `sbatch slurm/scale.sbatch` | What happens with larger inputs? Clip length, batch size, precision and number of texts, up to the memory limit | about 6 h | `outputs/scale-JOBID/bench.md` |

- The Nsight traces compare the original with the fastest version that still encodes the candidate texts on every pass.
  A version that caches the texts is timed as well, to show what caching saves.
- `QUICK=1 sbatch slurm/versions.sbatch` tries every step in about 20 minutes. Do this first, for both.
- A job that stopped goes on with `RESUME=outputs/versions-JOBID sbatch slurm/versions.sbatch`.
- Both ask for `node1`, the node where DCGM gave readings. Change `--nodelist` for another cluster.

All of these ask for `--partition=gpu`; give another `--partition` on the command line if yours has a different name. Results:
[PROFILING.md](PROFILING.md).

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `VLJEPA_CHECKPOINT_DIR` | `checkpoints` | weights |
| `VLJEPA_OUTPUT_DIR` | `outputs` | results and candidate cache |
| `VLJEPA_CONFIG` | `configs/cluster.yaml` | config used by the job scripts |
| `VLJEPA_PROJECT_DIR` | directory you submit from | project location |

`CUDA_VISIBLE_DEVICES` is set by Slurm and respected as is.

## All options

`uv run python main.py --help` lists them. The most useful:

| Option | Effect |
|---|---|
| `--num-frames N` | frames per clip or window; even. The community checkpoint was trained with 8 |
| `--candidates A B C` or `@file` | labels or answers to choose from |
| `--template "a video of {}"` | sentence built around each label in `classify` |
| `--query-free` | give the predictor the video only |
| `--segments N` | streaming: also split the finished video into N parts |
| `--set section.key=value` | override any config value, e.g. `--set streaming.variance_threshold=0.2` |
| `--output FILE` | where to write the JSON result |
| `--debug` | print every intermediate tensor shape |

Exit codes: 0 success, 1 failed validation, 2 invalid input, 3 missing weights or GPU out of memory.

## Troubleshooting

| Symptom | What to do |
|---|---|
| `Refusing to run ... in pretrained mode` | Expected for captioning and VQA. For other tasks, a download is missing: check `--mode status` |
| `CUDA out of memory` | Follow the hints in the message; first `--num-frames 4`, then `--set hardware.strategy=sequential` |
| Runs on the CPU although there is a GPU | The driver is too old for the installed CUDA build; see the note on `cu132` above |
| `NO ACCESS to meta-llama/...` | Accept the license and log in, or use `--allow-mirrors` |
| Sample download waits for minutes | Wikimedia limits downloads; the script waits as long as it asks. Any video of yours works too |
| Too many or too few decodes in streaming | Look at `change_score` in the output and set `streaming.variance_threshold` between its quiet and its peak values |
| Every label gets a rank, even wrong ones | Ranking is relative. Compare the cosine values |

## What has been tested

Verified on the laptop: half-precision outputs agree with float32 references, the vision encoder agrees with the stock
transformers model, inference runs with networking blocked, and the four sample clips are each retrieved by their own
description. That last one is a wiring check, not a benchmark.

Verified on a Slurm cluster (NVIDIA L40S, driver 570, PyTorch built for CUDA 12.8): `slurm/inference.sbatch` and the profiling
jobs.

Not verified: `slurm/streaming.sbatch` has only been dry-run with a stand-in for `srun`.
Loading the original (gated) Llama and EmbeddingGemma weights was tested with small stand-in files.
