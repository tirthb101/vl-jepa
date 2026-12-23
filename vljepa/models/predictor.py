"""VL-JEPA predictor: visual tokens + query tokens -> predicted answer embedding.

The last 8 transformer layers of Llama-3.2-1B, run without causal masking. This is not V-JEPA 2's
masked-video predictor (which vision_encoder.py discards).
"""

from __future__ import annotations

import re

import torch
from torch import nn
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRMSNorm, LlamaRotaryEmbedding

from vljepa.models.projections import fast_build, load_strict, masked_mean_pool, random_init_
from vljepa.utils.checkpoint_manager import CheckpointManager, Provenance
from vljepa.utils.debug import trace


class Predictor(nn.Module):
    def __init__(self, config: LlamaConfig, num_layers: int, visual_dim: int, shared_dim: int):
        super().__init__()
        self.visual_projection = nn.Linear(visual_dim, config.hidden_size)
        self.layers = nn.ModuleList(LlamaDecoderLayer(config, i) for i in range(num_layers))
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.output_projection = nn.Linear(config.hidden_size, shared_dim)
        self.rotary = LlamaRotaryEmbedding(config)
        # transformers' SDPA path applies a causal mask whenever attention_mask is None and the module
        # is flagged causal, so leaving this True would silently undo the bidirectional attention.
        for layer in self.layers:
            layer.self_attn.is_causal = False

    @classmethod
    def load(cls, ckpt: CheckpointManager, dtype: torch.dtype, attention: str, seed: int = 0) -> "Predictor":
        config = LlamaConfig(**ckpt.backbone_config("llama"))
        config._attn_implementation = attention
        keep, total = ckpt.cfg.model.predictor_layers, config.num_hidden_layers
        visual_dim = ckpt.backbone_config("vision_encoder")["hidden_size"]
        with fast_build(dtype):
            module = cls(config, keep, visual_dim, ckpt.cfg.model.shared_dim)

        src = ckpt.source("predictor")
        if not src.provenance.trained:
            random_init_(module, seed)
        if src.provenance is Provenance.UNTRAINED_INIT:
            def last_layers(key: str) -> str | None:  # model.layers.8.x -> layers.0.x, others skipped
                if key == "model.norm.weight":
                    return "norm.weight"
                m = re.match(r"model\.layers\.(\d+)\.(.+)", key)
                if m and int(m[1]) >= total - keep:
                    return f"layers.{int(m[1]) - (total - keep)}.{m[2]}"
                return None

            load_strict(module, ckpt.read(src.path, dtype, last_layers),
                        allow_missing=("visual_projection.", "output_projection."))
        elif src.provenance.trained:
            load_strict(module, ckpt.read(src.path, dtype))
        return module.requires_grad_(False).eval()

    @staticmethod
    def attention_mask(valid: torch.Tensor) -> torch.Tensor | None:
        """(B, L) validity -> (B, 1, L, L) where True means "row may attend to column".

        Every position sees every non-padding position in both directions. None (no padding at all)
        is equivalent and lets SDPA pick its fastest kernel.
        """
        if valid.all():
            return None
        length = valid.shape[1]
        return valid[:, None, None, :].expand(-1, 1, length, length)

    def forward(self, visual_tokens: torch.Tensor, query_embeds: torch.Tensor,
                query_mask: torch.Tensor) -> torch.Tensor:
        """(B, Nv, 1024), (B, Lq, 2048), (B, Lq) -> (B, 1536), not normalized."""
        dtype = self.visual_projection.weight.dtype
        visual = trace("predictor.visual_projection", self.visual_projection(visual_tokens.to(dtype)))
        # Visual tokens first, query appended after them (paper, Sec. 4.8 d).
        hidden = trace("predictor.input_sequence", torch.cat([visual, query_embeds.to(dtype)], dim=1))
        valid = torch.cat([query_mask.new_ones(visual.shape[:2]), query_mask], dim=1)
        mask = self.attention_mask(valid)
        if mask is not None:
            trace("predictor.attention_mask", mask)
        # One rotary position per element of the joint sequence. Padding is on the right, so it never
        # shifts the position of a real token.
        positions = torch.arange(hidden.shape[1], device=hidden.device)[None]
        rotary = self.rotary(hidden, positions)
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=mask, position_ids=positions, position_embeddings=rotary)
        hidden = trace("predictor.hidden_states", self.norm(hidden))
        pooled = trace("predictor.pooled", masked_mean_pool(hidden, valid))
        return trace("predictor.output", self.output_projection(pooled.to(dtype)))
