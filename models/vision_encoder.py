"""X-Encoder: frozen V-JEPA 2 ViT-L. Pixels -> the full sequence of visual tokens."""

from __future__ import annotations

import torch
from torch import nn
from transformers import VJEPA2Config, VJEPA2Model

from utils.checkpoint_manager import CheckpointManager, Provenance
from utils.debug import trace


class VisionEncoder(nn.Module):
    def __init__(self, encoder: nn.Module, config: VJEPA2Config):
        super().__init__()
        self.encoder = encoder
        self.config = config
        self.requires_grad_(False).eval()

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
        tokens = self.encoder(pixel_values_videos=pixels.to(next(self.parameters()).dtype)).last_hidden_state
        return trace("x_encoder.visual_tokens", tokens)
