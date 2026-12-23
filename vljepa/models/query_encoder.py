"""Query encoder: Llama-3.2-1B's tokenizer and token embedding table (no transformer layers)."""

from __future__ import annotations

import torch
from torch import nn

from vljepa.models.projections import fast_build, load_strict, random_init_
from vljepa.utils.checkpoint_manager import CheckpointManager, Provenance
from vljepa.utils.debug import trace
from vljepa.utils.tokenization import Tokenizer


class QueryEncoder(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, tokenizer: Tokenizer, pad_to_max: bool = False):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.tokenizer = tokenizer
        self.pad_to_max = pad_to_max

    @classmethod
    def load(cls, ckpt: CheckpointManager, dtype: torch.dtype, seed: int = 0) -> "QueryEncoder":
        conf, model_cfg = ckpt.backbone_config("llama"), ckpt.cfg.model
        tokenizer = Tokenizer(ckpt.tokenizer_dir("llama"), model_cfg.max_query_tokens)
        with fast_build(dtype):
            module = cls(conf["vocab_size"], conf["hidden_size"], tokenizer, model_cfg.pad_queries_to_max)
        src = ckpt.source("query_encoder")
        if src.provenance is Provenance.RANDOM:
            random_init_(module, seed)
        else:
            # Trained checkpoints use our key names, the original Llama file prefixes them with "model."
            load_strict(module, ckpt.read(
                src.path, dtype, lambda k: "embed_tokens.weight" if k.endswith("embed_tokens.weight") else None))
        return module.requires_grad_(False).eval()

    def forward(self, queries: list[str | None]) -> tuple[torch.Tensor, torch.Tensor]:
        """Texts -> embeddings (B, L, 2048) and mask (B, L), True on real tokens.

        None or "" means query-free: that row is entirely masked. If every row is query-free, L is 0
        and the predictor sees visual tokens only, as in the paper's first training stage.
        """
        device = self.embed_tokens.weight.device
        has_query = torch.tensor([bool(q) for q in queries])
        if not has_query.any():
            ids = torch.zeros(len(queries), 0, dtype=torch.long)
            mask = torch.zeros(len(queries), 0, dtype=torch.bool)
        else:
            ids, mask = self.tokenizer([q or "" for q in queries], self.pad_to_max)
            mask &= has_query[:, None]
        ids, mask = ids.to(device), mask.to(device)
        trace("query_encoder.token_ids", ids)
        trace("query_encoder.mask", mask)
        return trace("query_encoder.embeddings", self.embed_tokens(ids)), mask
