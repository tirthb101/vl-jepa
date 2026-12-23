"""X-Encoder: frozen V-JEPA 2 ViT-L. Pixels -> the full sequence of visual tokens."""

from __future__ import annotations

from functools import partial

import torch
from torch import nn
from transformers import VJEPA2Config, VJEPA2Model

from vljepa.utils.checkpoint_manager import CheckpointManager, Provenance
from vljepa.utils.debug import trace


def _rotate(attention: nn.Module, qk: torch.Tensor, positions: list) -> torch.Tensor:
    """Rotate queries or keys by the ready-made (sin, cos) tables for time, height and width."""
    parts, start = [], 0
    for (sin, cos), dim in zip(positions, (attention.d_dim, attention.h_dim, attention.w_dim)):
        part = qk[..., start : start + dim]
        start += dim
        even, odd = part.unflatten(-1, (-1, 2)).unbind(-1)
        parts.append(part * cos + torch.stack((-odd, even), dim=-1).flatten(-2) * sin)
    return torch.cat([*parts, qk[..., start:]], dim=-1)


class VisionEncoder(nn.Module):
    def __init__(self, encoder: nn.Module, config: VJEPA2Config):
        super().__init__()
        self.encoder = encoder
        self.config = config
        self.requires_grad_(False).eval()
        self._positions: dict = {}  # (tokens, dtype, device) -> sin/cos tables for time, height and width
        self.share_positions(True)

    def share_positions(self, enabled: bool) -> None:
        """Compute the rotary position tables once and use them in every layer and call.

        transformers computes the same tables again for the queries and the keys of every layer, which launches
        hundreds of small GPU kernels per clip. The output is identical. False restores that behaviour.
        """
        for layer in self.encoder.layer:
            attention = layer.attention
            if enabled:
                attention.get_position_ids = self._shared_positions
                attention.apply_rotary_embeddings = partial(_rotate, attention)
            else:  # uncover the class's own methods
                attention.__dict__.pop("get_position_ids", None)
                attention.__dict__.pop("apply_rotary_embeddings", None)

    def _build_positions(self, tokens: int, dtype: torch.dtype, device: torch.device) -> None:
        """Runs before the encoder, never inside it: compiled code must not own these tables."""
        if (tokens, dtype, device) in self._positions:
            return
        attention = self.encoder.layer[0].attention
        ids = type(attention).get_position_ids(attention, torch.empty(1, tokens, device=device))
        tables = []
        for position, dim in zip(ids, (attention.d_dim, attention.h_dim, attention.w_dim)):
            # Same steps in the same precision as transformers' rotate_queries_or_keys.
            omega = torch.arange(dim // 2, dtype=dtype, device=device)
            omega /= dim / 2.0
            angle = position.unsqueeze(-1) * (1.0 / 10000**omega)
            tables.append((angle.sin().repeat(1, 1, 1, 2), angle.cos().repeat(1, 1, 1, 2)))
        self._positions[tokens, dtype, device] = tables

    def _shared_positions(self, x: torch.Tensor, masks: torch.Tensor | None = None) -> list:
        if masks is not None:
            raise NotImplementedError("shared positions cover the full, unmasked sequence only")
        return self._positions[x.shape[1], x.dtype, x.device]

    @classmethod
    def load(cls, ckpt: CheckpointManager, dtype: torch.dtype, attention: str, seed: int = 0) -> "VisionEncoder":
        src = ckpt.source("vision_encoder")
        if src.provenance is Provenance.RANDOM:
            config = VJEPA2Config(**ckpt.backbone_config("vision_encoder"))
            config._attn_implementation = attention
            torch.manual_seed(seed)
            model = VJEPA2Model(config).to(dtype)
        else:
            model = VJEPA2Model.from_pretrained(src.path.parent, dtype=dtype, attn_implementation=attention,
                                                local_files_only=True)
        # VJEPA2Model also contains V-JEPA 2's own masked-video predictor. That is unrelated to the
        # VL-JEPA predictor and is dropped here.
        return cls(model.encoder, model.config)

    @property
    def tubelet_size(self) -> int:
        return self.config.tubelet_size

    def num_tokens(self, frames: int, size: int) -> int:
        return (frames // self.tubelet_size) * (size // self.config.patch_size) ** 2

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """(B, T, 3, H, W) -> (B, T/2 * H/16 * W/16, 1024). No pooling."""
        if pixels.ndim != 5 or pixels.shape[1] % self.tubelet_size:
            raise ValueError(f"expected (B, T, 3, H, W) with T a multiple of {self.tubelet_size}, "
                             f"got {tuple(pixels.shape)}")
        trace("x_encoder.input_pixels", pixels)
        weight = next(self.parameters())
        self._build_positions(self.num_tokens(pixels.shape[1], pixels.shape[-1]), weight.dtype, weight.device)
        tokens = self.encoder(pixel_values_videos=pixels.to(weight.dtype)).last_hidden_state
        return trace("x_encoder.visual_tokens", tokens)
