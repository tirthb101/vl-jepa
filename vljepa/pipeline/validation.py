"""`--mode validate`: run every stage once on real hardware and check shapes, masks and placement."""

from __future__ import annotations

import torch

from vljepa.models.predictor import Predictor
from vljepa.utils.checkpoint_manager import COMPONENTS


def run_validation(pipe, media: dict) -> dict:
    """Uses the given image/video, or noise. Covers the Y-Decoder only where running it is allowed."""
    cfg, model = pipe.cfg, pipe.model
    result = pipe._begin("features" if not pipe.structural else "caption") | {"task": "validate"}
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: object = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": str(detail)})

    frames, size, dim = cfg.vision.num_frames, cfg.vision.image_size, cfg.model.shared_dim
    if media["image"] or media["video"]:
        pixels = pipe._pixels(**media)
    else:
        pixels = torch.randn(1, frames, 3, size, size, generator=torch.Generator().manual_seed(cfg.seed))

    usable = [c for c in COMPONENTS if pipe.structural or pipe.checkpoints.source(c).provenance.trained]
    tokens = model.encode_vision(pixels)
    vision = model.component("vision_encoder")
    expected = (1, vision.num_tokens(frames, size), vision.config.hidden_size)
    check("vision tokens: full sequence, not pooled", tuple(tokens.shape) == expected, tuple(tokens.shape))
    check("vision tokens finite", tokens.isfinite().all())
    check("vision output on target device", tokens.device.type == pipe.devices.device_for("vision_encoder").type,
          tokens.device)

    if {"query_encoder", "predictor"} <= set(usable):
        encoder = model.component("query_encoder")
        with torch.inference_mode():
            embeds, mask = encoder(["What is happening?", "Why?", None])
        check("query mask marks real tokens only", mask[0].sum() > mask[1].sum() > 0 and mask[2].sum() == 0,
              mask.sum(1).tolist())
        check("query length within limit", mask.shape[1] <= cfg.model.max_query_tokens, mask.shape[1])
        predictor: Predictor = model.component("predictor")
        check("predictor layers", len(predictor.layers) == cfg.model.predictor_layers, len(predictor.layers))
        check("predictor not causal", not any(l.self_attn.is_causal for l in predictor.layers))

        out = {q: model.predict(tokens, [q]) for q in ("What is happening?", None)}
        for q, e in out.items():
            check(f"prediction shape ({'query' if q else 'query-free'})", tuple(e.shape) == (1, dim), tuple(e.shape))
            check(f"prediction finite, unit length ({'query' if q else 'query-free'})",
                  e.isfinite().all() and abs(float(e.norm()) - 1) < 1e-3)
        # Padding must not matter: the same query alone and padded next to a longer one.
        alone = model.predict(tokens, ["Why?"])
        padded = model.predict(tokens.expand(2, -1, -1), ["Why?", "What is the person in the video doing now?"])[:1]
        similarity = float((alone * padded).sum())
        check("padding does not change the prediction", similarity > 0.999, f"cosine {similarity:.6f}")

    if "text_encoder" in usable:
        texts = model.encode_text(["a dog", "a much longer description of a dog running on the beach"])
        check("text embedding shape", tuple(texts.shape) == (2, dim), tuple(texts.shape))
        check("text embeddings finite", texts.isfinite().all())
    if "text_decoder" in usable:
        model.cfg.decoding.max_new_tokens = 8
        decoded = model.decode(torch.nn.functional.normalize(torch.randn(1, dim), dim=-1))
        check("decoder returns one text per embedding", len(decoded) == 1)

    result["components_checked"] = usable
    result["components_skipped"] = [c for c in COMPONENTS if c not in usable]
    result["checks"] = checks
    result["passed"] = all(c["ok"] for c in checks)
    return result
