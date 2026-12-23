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

**Documentation:** [Architecture, with diagrams](docs/ARCHITECTURE.md) · [Running locally and on Slurm](docs/RUNNING.md) ·
[Profiling on an L40S](docs/PROFILING.md)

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

## What works today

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

### Weights found

| Source | Kind | Contents |
|---|---|---|
| `facebook/vjepa2-vitl-fpc64-256` | official backbone | X-Encoder, used as is |
| `meta-llama/Llama-3.2-1B`, `google/embeddinggemma-300m` | official backbones, gated | starting points for predictor and Y-Encoder; not a trained VL-JEPA |
| `delong-chen/VL-JEPA`, `delong-chen/VL-JEPA-SFT` | first author's repos, gated | **only a README; no weight files are listed** |
| `cun-bjy/open-vljepa` | **community** re-implementation | trained query embeddings, predictor, Y-Encoder; no decoder |
| `facebookresearch` on GitHub | official | no VL-JEPA repository |

The community checkpoint has this exact architecture, but was trained on CC3M and MSR-VTT with 8 GPUs, against the
paper's 192 GPUs for 4 weeks. Its author reports 23.9 % text-to-video R@1 on a 500-video MSR-VTT pool. Do not quote its results as VL-JEPA's.

`VLA-JEPA` (many Hugging Face hits) is a different, robotics model.

## Speed on an L40S

One 8-frame clip takes 44 ms in the model, plus 142 ms to decode the video on the CPU. The GPU waits for about half of the
model time, and `torch.compile` makes the model at least 2.3 times faster in our tests. It is not built into `main.py`
yet. Charts and details: [docs/PROFILING.md](docs/PROFILING.md).

## Two run modes

- **`pretrained`** (default). Before loading anything, checks that every needed component is trained *and* that the
  checkpoint's manifest lists the task. Otherwise it exits with the reasons.
- **`architecture`** (`--architecture-validation`). Missing components get seeded random weights. Results carry
  `"semantically_meaningful": false`, and generated text appears only as `random_weights_output`.

## Choices the paper leaves open, and deviations

1. **Y-Decoder.** The paper says only that it is "lightweight" and "not involved during the main training phase"; v2
   has no appendix, architecture or training recipe for it. `PrefixDecoder` (a linear map to 8 prefix vectors for a small
   causal LM) is this project's own design behind a replaceable interface. It is untrained.
2. **Y-Encoder precision** is bfloat16, not FP16: EmbeddingGemma does not support float16 activations.
3. **Y-Encoder pooling** is a mean over non-padding tokens plus one linear layer, without EmbeddingGemma's own two
   dense layers. The paper mentions only "a linear projection head"; the community checkpoint does the same.
4. **Final norm and positions.** Llama's final RMSNorm is kept, and one rotary position is assigned per element of the
   sequence [visual, query]. The paper does not specify either; the checkpoint was trained this way.
5. **Padding** goes only to the longest query in the batch, not always to 512. Tests show the result is identical;
   `model.pad_queries_to_max` restores fixed-length padding.
6. **Resizing.** 256 for the community checkpoint (its training setting), 292 then center crop for plain V-JEPA 2.
7. **Online change detection.** The paper suggests average pooling and a local-variance threshold but gives no values.
   Thresholds in the config are starting points to tune. The clustering procedure it actually evaluates (Sec. 4.6)
   needs the whole stream, and is available as `--segments N`.

## Adding trained weights later

Put a directory under `checkpoints/` with a `manifest.json` and one safetensors file per component, using this project's
key names, and set `vl_jepa_checkpoint` to its name. `scripts/download_models.py` is a complete example of the
conversion. Loading is strict: missing or unexpected keys are errors.

```json
{"id": "my-run", "provenance": "user", "capabilities": ["embed", "classify", "retrieve", "caption"],
 "components": {"query_encoder": "query_encoder.safetensors", "predictor": "predictor.safetensors",
                "text_encoder": "text_encoder.safetensors", "text_decoder": "text_decoder.safetensors"},
 "training_settings": {"num_frames": 8, "resize_shortest_edge": 256, "default_query": "Describe the video."}}
```

`provenance` is `official`, `community` or `user`. Task names: `embed`, `classify`, `retrieve`, `vqa_candidates`,
`vqa_open`, `caption`.

## Tests

```bash
uv run pytest                      # everything; tests needing weights or a GPU are skipped if absent
uv run pytest -m "not weights"     # a few seconds, no downloads
```

Verified on the laptop: half-precision outputs agree with float32 references, the vision encoder agrees with the stock
transformers model, inference runs with networking blocked, and the four sample clips are each retrieved by their own
description. That last one is a wiring check, not a benchmark.

Verified on a Slurm cluster (NVIDIA L40S, driver 570, PyTorch built for CUDA 12.8): `slurm/inference.sbatch` and the jobs in
`profiling/`.

Not verified: `slurm/streaming.sbatch` has only been dry-run with a stand-in for `srun`.
Loading the original (gated) Llama and EmbeddingGemma weights was tested with small stand-in files.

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
