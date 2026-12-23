# Weights

## Sources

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

## Two run modes

- **`pretrained`** (default). Before loading anything, checks that every needed component is trained *and* that the
  checkpoint's manifest lists the task. Otherwise it exits with the reasons.
- **`architecture`** (`--architecture-validation`). Missing components get seeded random weights. Results carry
  `"semantically_meaningful": false`, and generated text appears only as `random_weights_output`.

## Adding trained weights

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
