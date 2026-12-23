# Profiling results

Inference on one NVIDIA L40S. Unless a table says otherwise: 8 frames, batch 1, 4 candidate texts, fp16. Times cover
the model only; decoding the video on the CPU adds 142 ms per clip.

## What was done

- Timed every stage of the model.
- Traced every GPU kernel with the PyTorch profiler and Nsight Systems.
- Measured time, throughput, memory and energy for 2 to 64 frames, batches of 1 to 128, and fp16, bf16 and fp32.
- Tested three changes to the code that make the model faster, alone and together.

## Results

- The model takes **44 ms** per clip.
- The GPU works for only about **half** of that time. The rest is waiting for the CPU to launch small kernels.
- `torch.compile` makes the model **2.5 times faster**. All three changes with CUDA graphs make it **3.2 times faster**.
- Throughput is best at about **64 frames per batch in total**, for every clip length.
- The model needs 2.1 GiB of GPU memory for one clip, and 20 GiB for 2,048 frames at once.

### Time per stage

![Time per stage of the model. The X-Encoder takes 22.3 ms, the Y-Encoder 14.1 and the predictor 9.0.](images/profile-stages.svg)

### GPU working or waiting

| Network | Time | Kernels running | Kernel launches |
|---|---|---|---|
| X-Encoder | 22.3 ms | 10.7 ms | 3,083 |
| Predictor | 9.0 ms | 8.3 ms | 380 |
| Y-Encoder | 14.1 ms | 4.3 ms | 2,167 |

### Clip length and batch size

![Frames per second for clips of 2 to 64 frames and batches of 1 to 128. The best value of every row is at 64 frames per batch in total.](images/profile-grid.svg)

### Precision

| Precision | Time | Energy per clip | Peak memory |
|---|---|---|---|
| fp16 | 44.4 ms | 9.3 J | 2,188 MiB |
| bf16 | 44.3 ms | 9.0 J | 2,188 MiB |
| fp16, eager attention | 53.7 ms | 13.5 J | 2,409 MiB |
| fp32 | 99.8 ms | 31.0 J | 3,994 MiB |

### Speedups

![Model time with each change, from 46.3 ms for the original code to 14.6 ms with all three changes and CUDA graphs.](images/profile-speedups.svg)

Times faster than the original code, by frames / batch size. Median of 3 runs, all measured in one job, where the original
code took 46.3 ms at 8 / 1. Computing the position tables once is now the default.

| Change | 8 / 1 | 8 / 8 | 32 / 1 | 64 / 1 |
|---|---|---|---|---|
| Position tables computed once | 1.41 | 1.02 | 1.04 | 1.02 |
| Cached candidate texts | 1.48 | 1.09 | 1.17 | 1.08 |
| `torch.compile` | 2.53 | 1.24 | 1.31 | 1.16 |
| `torch.compile` + CUDA graphs | 2.77 | 1.26 | 1.35 | 1.17 |
| Tables once + `torch.compile` | 2.62 | 1.30 | 1.36 | 1.19 |
| All three, with CUDA graphs | 3.17 | 1.31 | 1.41 | 1.20 |

- **Large inputs gain less**, because there the GPU is already busy.
- **Energy** per clip falls from 8.7 to 4.5 J with all three changes at 8 / 1.
- **Scores** stay identical with the first two changes. `torch.compile` changes them by up to 0.007.
- **The first clip** takes 17 to 64 seconds with `torch.compile`.
- **Cached texts** help only when the candidates stay the same between clips.
