# Profiling on an NVIDIA L40S

Where one inference run spends its time, memory and energy, and what makes it faster. Measured in December 2026 with
[`profiling/`](../profiling) on one GPU of a Slurm cluster. Inference only.

1. [Main results](#1-main-results)
2. [Setup](#2-setup)
3. [Where the time goes](#3-where-the-time-goes)
4. [Input size, memory and precision](#4-input-size-memory-and-precision)
5. [Speedups](#5-speedups)
6. [Run it yourself](#6-run-it-yourself)
7. [Limits](#7-limits)

## 1. Main results

- One clip takes **192 ms**, and 142 ms of that is video decoding on the CPU. The model itself takes 44 ms.
- The GPU works for only about **half** of the model's time. The two encoders launch thousands of tiny kernels, and the
  GPU waits for the CPU to launch the next one.
- `torch.compile` makes the model **at least 2.3 times faster** on one clip, and at least 2.5 times with CUDA graphs. On
  large inputs the gain is 1.15 to 1.3 times.
- Throughput peaks at about **64 frames per batch in total**, for every clip length.
- Memory is no obstacle in fp16: 2.1 GiB at the baseline, and 20 GiB for 2,048 frames at once.

None of these speedups is built into `main.py` yet. They live in [`profiling/study.py`](../profiling/study.py).

## 2. Setup

| Item | Value |
|---|---|
| GPU | 1 x NVIDIA L40S, 48 GB, 350 W limit |
| CPU and memory | 16 cores, 64 GB |
| Software | driver 570.86.10, CUDA 12.8, PyTorch 2.11.0, transformers 5.27.1 |
| Task | classification of `examples/sample.mp4` (384 frames, 480 x 270) |
| Baseline | 8 frames, batch 1, 4 candidate texts, fp16 (Y-Encoder: bf16), SDPA attention |

Times are the median of 9 runs of 20 seconds in 3 separate processes, in random order. The slowest and fastest run of a
setting differ by at most 2.8 %. Stage times wait for the GPU at every boundary. Larger batches repeat the same clip.

## 3. Where the time goes

![Time per stage. Decoding the video takes 141.8 of 192 ms; the X-Encoder takes 22.3, the Y-Encoder 14.1 and the predictor 9.0 ms.](images/profile-stages.svg)

| Network | Time | Kernels running | Launches per clip |
|---|---|---|---|
| X-Encoder | 22.3 ms | 10.7 ms | 3,083 |
| Predictor | 9.0 ms | 8.3 ms | 380 |
| Y-Encoder | 14.1 ms | 4.3 ms | 2,167 |

The predictor does more arithmetic than the X-Encoder (1,075 against 725 GFLOP) in less than half the time, because it
uses few large kernels. One cause of the X-Encoder's many launches is that `transformers` rebuilds the same rotary
position tables in all 24 layers.

`read_video` reads the whole file twice, once to count frames and once to pick them. Reading it once returned identical
frames and cut decoding from 97 to 71 ms when decoding was timed alone.

## 4. Input size, memory and precision

![Frames per second for clips of 2 to 64 frames and batches of 1 to 128. The best value of every row is at 64 frames per batch in total.](images/profile-grid.svg)

One run per size. Beyond about 64 frames in total, larger batches only add delay. There the card draws more than 310 W of
its 350 W and lowers its clock, so power is the likely limit.

| Precision, at the baseline | Time | Energy per clip | Peak memory |
|---|---|---|---|
| fp16 | 44.4 ms | 9.3 J | 2,188 MiB |
| bf16 | 44.3 ms | 9.0 J | 2,188 MiB |
| fp16, eager attention | 53.7 ms | 13.5 J | 2,409 MiB |
| fp32 | 99.8 ms | 31.0 J | 3,994 MiB |

With 64 frames or more per batch, bf16 was 2 to 5 % faster than fp16. In fp32 memory grows much faster with clip length:
one clip of 64 frames needs 22 GiB, against 2.6 GiB in fp16.

## 5. Speedups

![Model time with each change, from 44.4 ms as shipped to 17.7 ms or less with torch.compile and CUDA graphs.](images/profile-speedups.svg)

Times faster than the code as shipped, by frames / batch size:

| Version | 8 / 1 | 8 / 8 | 32 / 1 | 64 / 1 |
|---|---|---|---|---|
| Position tables computed once | 1.37 | 1.02 | 1.01 | 1.00 |
| Cached candidate texts | 1.21 | 1.10 | 1.17 | 1.07 |
| `torch.compile` | 2.31 | 1.24 | 1.29 | 1.15 |
| Tables once + `torch.compile` | 2.39 | 1.28 | 1.32 | 1.17 |
| `torch.compile` + CUDA graphs | 2.52 | 1.25 | 1.30 | 1.16 |

> **These are cautious values.** An earlier version of `study.py` ran PyTorch's profiler between measurements, which
> slowed every later launch in the same process. Only "tables once" at 8 / 1 ran before that, and it ran only once. The
> comparison uses unaffected runs of the code as shipped, so the real gains should be equal or larger. The script now
> profiles after all timing. A rerun is pending, also for a version that combines all three changes with CUDA graphs.

Computing the tables once and caching the texts leave every score identical. `torch.compile` changes scores by up to
0.007, and we have not checked whether that can change a ranking. Its first clip takes 18 to 62 seconds, so it pays off
only for long-running jobs.

## 6. Run it yourself

From the project directory on the cluster, after [setup](RUNNING.md#on-a-slurm-cluster):

```bash
sbatch --export=ALL,PARTS="sweep trace nsys" profiling/profile.sbatch    # overview: times, memory, kernels, timeline
sbatch profiling/study.sbatch              # the long study: 5 tasks, one GPU at a time
sbatch --array=1 profiling/study.sbatch    # only the speedups; 2 = grid, 3-5 = repeats
```

Results go to `outputs/profile-JOBID/report.md` and `outputs/study-JOBID/study.md`, with CSV and JSON files beside them.
`profile.sbatch` also has an `ncu` part, which runs by default and needs permission to read GPU counters.
Both scripts ask for `--partition=gpu` and 16 CPUs; change this on the command line if your cluster differs.

The charts here come from [`data/profiling.json`](data/profiling.json) through `python docs/make_figures.py`.

## 7. Limits

- One sample clip. GPU times should carry over to other videos, but decoding times will not.
- One type of GPU, on a node shared with other jobs.
- No hardware counters (cache, memory bandwidth), because the cluster does not let users read them.
- Community weights. Speed depends on the architecture, not on the values of the weights.
- Training has not been measured.
