"""Y-Encoder: EmbeddingGemma-300M + linear projection. Answer text -> shared embedding space."""

from __future__ import annotations

import torch
from torch import nn
from transformers import Gemma3TextConfig, Gemma3TextModel

from vljepa.models.projections import fast_build, load_strict, masked_mean_pool, random_init_
from vljepa.utils.checkpoint_manager import CheckpointManager, Provenance
from vljepa.utils.debug import trace
from vljepa.utils.tokenization import Tokenizer


class TextEncoder(nn.Module):
    def __init__(self, backbone: nn.Module, hidden_size: int, shared_dim: int, tokenizer: Tokenizer):
        super().__init__()
        self.backbone = backbone
        self.projection = nn.Linear(hidden_size, shared_dim)
        self.tokenizer = tokenizer

    @classmethod
    def load(cls, ckpt: CheckpointManager, dtype: torch.dtype, attention: str, seed: int = 0) -> "TextEncoder":
        config = Gemma3TextConfig(**ckpt.backbone_config("text_encoder"))
        config._attn_implementation = attention
        tokenizer = Tokenizer(ckpt.tokenizer_dir("text_encoder"), ckpt.cfg.model.max_target_tokens)
        with fast_build(dtype):
            module = cls(Gemma3TextModel(config), config.hidden_size, ckpt.cfg.model.shared_dim, tokenizer)

        src = ckpt.source("text_encoder")
        if not src.provenance.trained:
            random_init_(module, seed)
        if src.provenance is Provenance.UNTRAINED_INIT:
            load_strict(module, ckpt.read(src.path, dtype, lambda k: "backbone." + k.removeprefix("model.")),
                        allow_missing=("projection.",))
        elif src.provenance.trained:
            load_strict(module, ckpt.read(src.path, dtype))
        return module.requires_grad_(False).eval()

    def forward(self, texts: list[str]) -> torch.Tensor:
        """Texts -> (B, 1536), not normalized."""
        ids, mask = (x.to(self.projection.weight.device) for x in self.tokenizer(texts))
        trace("y_encoder.token_ids", ids)
        hidden = self.backbone(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        trace("y_encoder.hidden_states", hidden)
        pooled = masked_mean_pool(hidden, mask).to(self.projection.weight.dtype)
        return trace("y_encoder.output", self.projection(pooled))
