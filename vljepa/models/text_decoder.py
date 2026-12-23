"""Y-Decoder: predicted embedding -> text.

The paper specifies only that this decoder is "lightweight", is "not involved during the main training
phase", and reads out the (optionally average-pooled) predicted embedding. It gives no architecture and
no training recipe, and no weights are released.

``TextDecoder`` is the interface the pipeline relies on. ``PrefixDecoder`` is OUR interpretation: a
learned linear map turns the embedding into a few prefix vectors for a small causal LM. That map must be
trained; an off-the-shelf LLM has never seen this embedding space and cannot decode it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from vljepa.models.projections import load_strict, random_init_
from vljepa.utils.checkpoint_manager import CheckpointManager
from vljepa.utils.debug import trace
from vljepa.utils.tokenization import Tokenizer


class TextDecoder(nn.Module, ABC):
    @abstractmethod
    def generate(self, embedding: torch.Tensor, max_new_tokens: int) -> list[str]:
        """(B, 1536) unit-length embeddings -> B texts."""


class PrefixDecoder(TextDecoder):
    def __init__(self, config: LlamaConfig, shared_dim: int, prefix_tokens: int, tokenizer: Tokenizer):
        super().__init__()
        self.prefix_tokens = prefix_tokens
        self.prefix_projection = nn.Linear(shared_dim, prefix_tokens * config.hidden_size)
        self.lm = LlamaForCausalLM(config)
        self.tokenizer = tokenizer

    @classmethod
    def load(cls, ckpt: CheckpointManager, dtype: torch.dtype, attention: str, seed: int = 0) -> "PrefixDecoder":
        config = LlamaConfig(**ckpt.backbone_config("text_decoder"))
        config._attn_implementation = attention
        model_cfg = ckpt.cfg.model
        tokenizer = Tokenizer(ckpt.tokenizer_dir("llama"), model_cfg.max_target_tokens)
        module = cls(config, model_cfg.shared_dim, model_cfg.decoder_prefix_tokens, tokenizer).to(dtype)
        src = ckpt.source("text_decoder")
        if src.provenance.trained:
            load_strict(module, ckpt.read(src.path, dtype), allow_missing=("lm.lm_head.",))
            module.lm.tie_weights()
        else:
            random_init_(module, seed)
        return module.requires_grad_(False).eval()

    def generate(self, embedding: torch.Tensor, max_new_tokens: int) -> list[str]:
        weight = self.prefix_projection.weight
        prefix = self.prefix_projection(embedding.to(weight.device, weight.dtype))
        prefix = trace("y_decoder.prefix", prefix.view(len(embedding), self.prefix_tokens, -1))
        ids = self.lm.generate(
            inputs_embeds=prefix,
            attention_mask=torch.ones(prefix.shape[:2], dtype=torch.long, device=prefix.device),
            max_new_tokens=max_new_tokens, do_sample=False,
            eos_token_id=self.tokenizer.eos_id, pad_token_id=self.tokenizer.pad_id,
        )
        trace("y_decoder.generated_ids", ids)
        return [self.tokenizer.decode(row.tolist()).strip() for row in ids]
