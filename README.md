# VL-JEPA inference pipeline

An unofficial, modular PyTorch implementation of
[VL-JEPA: Joint Embedding Predictive Architecture for Vision-language](https://arxiv.org/abs/2512.10942) for inference,
on a 4 GB laptop GPU or a Slurm cluster. Not affiliated with Meta or the paper's authors.

```mermaid
flowchart LR
    v[/"image or video"/]:::data --> X["<b>X-Encoder</b><br/>V-JEPA 2 ViT-L"]:::backbone
    q[/"question"/]:::data --> Q["<b>Query encoder</b><br/>Llama token table"]:::trained
    X --> P["<b>Predictor</b><br/>8 Llama layers,<br/>bidirectional"]:::trained
    Q --> P
    P --> S["shared space<br/>1536 dimensions"]:::data
    c[/"candidate texts"/]:::data --> Y["<b>Y-Encoder</b><br/>EmbeddingGemma"]:::trained
    Y --> S
    S --> r[/"best label, answer<br/>or video"/]:::data
    S -.-> D["<b>Y-Decoder</b><br/>no trained weights"]:::missing -.-> t[/"text"/]:::data

    classDef backbone fill:#cfe2ff,stroke:#2a5db0,color:#10233f
    classDef trained fill:#d3f0dc,stroke:#2b8a4b,color:#0f2f1b
    classDef missing fill:#fbdcdc,stroke:#c03535,color:#4a1212,stroke-dasharray:6 4
    classDef data fill:#f1f3f5,stroke:#868e96,color:#212529
```

Blue: official weights. Green: community-trained weights. Red: untrained.

## Quick start

**Local** (Linux, [uv](https://docs.astral.sh/uv/), about 12 GB of disk, NVIDIA GPU recommended)

```bash
git clone <repository-url> vl-jepa && cd vl-jepa
scripts/setup.sh --allow-mirrors      # environment, weights, sample clips

uv run python main.py --mode streaming --video examples/sample.mp4 --selective-decoding \
    --candidates "playing guitar" "playing basketball" "cooking" "a train arriving"
```

**Slurm** (run setup on a login node with internet; jobs then run offline)

```bash
export VLJEPA_CHECKPOINT_DIR=/scratch/$USER/vljepa/checkpoints VLJEPA_OUTPUT_DIR=/scratch/$USER/vljepa/outputs
scripts/setup.sh --allow-mirrors

sbatch --account=ACCOUNT --partition=PARTITION slurm/inference.sbatch
sbatch --account=ACCOUNT --partition=PARTITION slurm/streaming.sbatch --video /data/long.mp4 --candidates @labels.txt
```

`--allow-mirrors` fetches the Llama and EmbeddingGemma tokenizers from public re-uploads instead of the gated official
repositories. Every mode, option and common problem is covered in [docs/RUNNING.md](docs/RUNNING.md).

## What works

**Meta has not released VL-JEPA weights** (checked 22 Dec 2026). What each task can do therefore depends on what
else exists:

| Task | Pretrained mode | Weights used |
|---|---|---|
| Image / video features | yes | Meta's V-JEPA 2 ViT-L |
| Embedding prediction, classification, text-to-video retrieval | yes, at community quality | V-JEPA 2 + community VL-JEPA checkpoint |
| Streaming with selective decoding | yes; labels from `--candidates`, otherwise decode points only | same |
| Captioning, open-ended VQA | **refused**: no trained Y-Decoder exists | - |
| VQA with candidate answers | **refused**: the community checkpoint was not trained on VQA | - |

Every task also runs in architecture validation mode, where missing parts are random and outputs are meaningless.

Where the weights come from, how good they are, and how to add your own: [docs/WEIGHTS.md](docs/WEIGHTS.md).

## Speed

On an NVIDIA L40S the original model took about 45 ms for one 8-frame clip, and the GPU waited for about half of that time.
`torch.compile` makes it 2.5 times faster, and three changes together make it 3.2 times faster. One of the three, computing
the position tables once, is now the default. The other two are tested in `profiling/study.py` but are not switched on in
`main.py`.

![Model time with each change, from 46.3 ms for the original code to 14.6 ms with all three changes and CUDA graphs.](docs/images/profile-speedups.svg)

All results: [docs/PROFILING.md](docs/PROFILING.md).

## Repository layout

| Path | Contents |
|---|---|
| `main.py` | the command line: one mode per task |
| `vljepa/models/` | the five components, and `vl_jepa.py`, which loads and connects them |
| `vljepa/pipeline/` | the tasks: classify, retrieve, embed, streaming with selective decoding |
| `vljepa/utils/` | config, weights, device placement, video reading, tokenization |
| `configs/` | settings for a laptop (`local.yaml`) and a cluster (`cluster.yaml`), and the backbone configs |
| `scripts/` | setup, and downloads of weights and sample clips |
| `slurm/` | all Slurm jobs, for inference and for profiling |
| `profiling/` | the measurement scripts that the profiling jobs run |
| `docs/` | the documents below, with their figures |
| `examples/` | sources and licenses of the sample clips |
| `tests/` | the test suite |

Weights go to `checkpoints/` and results to `outputs/`. Both are created when needed and stay out of git.

## Documentation

- [Architecture](docs/ARCHITECTURE.md): how the model works, with diagrams, and where it differs from the paper
- [Running](docs/RUNNING.md): every mode and option, on your own machine and on Slurm
- [Weights](docs/WEIGHTS.md): sources, run modes, adding trained weights
- [Profiling](docs/PROFILING.md): time, memory, energy and speedups on an L40S

## Tests

```bash
uv run pytest                      # everything; tests needing weights or a GPU are skipped if absent
uv run pytest -m "not weights"     # a few seconds, no downloads
```

## Licenses and credits

No weights or media are stored in this repository; the scripts download them. Their own terms apply:

| Item | License |
|---|---|
| V-JEPA 2 weights | MIT |
| Community checkpoint `cun-bjy/open-vljepa` by Junyeob Baek | Llama 3.2 Community License and Gemma Terms. Built with Llama |
| Llama 3.2 tokenizer, EmbeddingGemma tokenizer | Llama 3.2 Community License; Gemma Terms |
| Sample clips | see [examples/README.md](examples/README.md) |

```bibtex
@article{chen2025vljepa,
  title   = {VL-JEPA: Joint Embedding Predictive Architecture for Vision-language},
  author  = {Chen, Delong and Shukor, Mustafa and Moutakanni, Th{\'e}o and Chung, Willy and Yu, Jade and
             Kasarla, Tejaswi and Bang, Yejin and Bolourchi, Allen and LeCun, Yann and Fung, Pascale},
  journal = {arXiv preprint arXiv:2512.10942},
  year    = {2025}
}
```
