# Profiling results

Inference on one NVIDIA L40S. Unless a table says otherwise: 8 frames, batch 1, 4 candidate texts, fp16.

## What was done

- Timed every stage from video file to answer.
- Traced every GPU kernel with the PyTorch profiler and Nsight Systems.
- Measured time, throughput, memory and energy for 2 to 64 frames, batches of 1 to 128, and fp16, bf16 and fp32.
- Tested five changes to the code that make the model faster.

## Results

- One clip takes **192 ms**: 142 ms to decode the video on the CPU and 44 ms in the model.
- The GPU works for only about **half** of the model time. The rest is waiting for the CPU to launch small kernels.
- `torch.compile` makes the model at least **2.3 times faster**, and at least 2.5 times with CUDA graphs.
- Throughput is best at about **64 frames per batch in total**, for every clip length.
- The model needs 2.1 GiB of GPU memory for one clip, and 20 GiB for 2,048 frames at once.

### Time per stage

![Time per stage. Decoding the video takes 141.8 of 192 ms; the X-Encoder takes 22.3, the Y-Encoder 14.1 and the predictor 9.0 ms.](images/profile-stages.svg)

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

![Model time with each change, from 44.4 ms as shipped to 17.7 ms or less with torch.compile and CUDA graphs.](images/profile-speedups.svg)

Times faster than the code as shipped, by frames / batch size. Apart from 1.37, all values are lower bounds.

| Change | 8 / 1 | 8 / 8 | 32 / 1 | 64 / 1 |
|---|---|---|---|---|
| Position tables computed once | 1.37 | 1.02 | 1.01 | 1.00 |
| Cached candidate texts | 1.21 | 1.10 | 1.17 | 1.07 |
| `torch.compile` | 2.31 | 1.24 | 1.29 | 1.15 |
| Tables once + `torch.compile` | 2.39 | 1.28 | 1.32 | 1.17 |
| `torch.compile` + CUDA graphs | 2.52 | 1.25 | 1.30 | 1.16 |

The first two changes leave the scores identical. `torch.compile` changes them by up to 0.007, and its first clip takes 18
to 62 seconds. These changes are in [`profiling/study.py`](../profiling/study.py), not in `main.py`.
