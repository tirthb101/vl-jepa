"""VL-JEPA assembled from its components, each loaded the first time it is needed."""

from __future__ import annotations

import logging
import time

import torch

from vljepa.models.predictor import Predictor
from vljepa.models.projections import normalize
from vljepa.models.query_encoder import QueryEncoder
from vljepa.models.text_decoder import PrefixDecoder, TextDecoder
from vljepa.models.text_encoder import TextEncoder
from vljepa.models.vision_encoder import VisionEncoder
from vljepa.utils.checkpoint_manager import CheckpointManager
from vljepa.utils.config import Config
from vljepa.utils.debug import trace
from vljepa.utils.device_manager import DeviceManager

log = logging.getLogger("vljepa")

# To swap a component, register another class with the same `load` signature and call interface.
FACTORIES = {
    "vision_encoder": lambda ck, dt, at, sd: VisionEncoder.load(ck, dt, at, sd),
    "query_encoder": lambda ck, dt, at, sd: QueryEncoder.load(ck, dt, sd),
    "predictor": lambda ck, dt, at, sd: Predictor.load(ck, dt, at, sd),
    "text_encoder": lambda ck, dt, at, sd: TextEncoder.load(ck, dt, at, sd),
    "text_decoder": lambda ck, dt, at, sd: PrefixDecoder.load(ck, dt, at, sd),
}


class VLJEPA:
    def __init__(self, cfg: Config, checkpoints: CheckpointManager, devices: DeviceManager):
        self.cfg, self.checkpoints, self.devices = cfg, checkpoints, devices
        self._loaded: dict[str, torch.nn.Module] = {}

    def component(self, name: str):
        if name not in self._loaded:
            src = self.checkpoints.source(name)
            if not src.provenance.trained and self.cfg.run_mode != "architecture":
                # Last line of defence; CheckpointManager.require() reports this earlier and better.
                raise RuntimeError(f"{name} has no trained weights and run_mode is 'pretrained'")
            start = time.perf_counter()
            self._loaded[name] = FACTORIES[name](
                self.checkpoints, self.devices.dtype_for(name), self.cfg.hardware.attention, self.cfg.seed)
            log.info("loaded %-15s %5.1fs  %s", name, time.perf_counter() - start, src.provenance.value)
        return self._loaded[name]

    def release(self, name: str) -> None:
        """Forget a component entirely, freeing its RAM and VRAM."""
        if self._loaded.pop(name, None) is not None:
            self.devices.empty_cache()

    @torch.inference_mode()
    def encode_vision(self, pixels: torch.Tensor) -> torch.Tensor:
        """(B, T, 3, H, W) -> all visual tokens (B, Nv, 1024)."""
        module = self.component("vision_encoder")
        with self.devices.use("vision_encoder", module) as device:
            return module(pixels.to(device))

    @torch.inference_mode()
    def predict(self, visual_tokens: torch.Tensor, queries: list[str | None]) -> torch.Tensor:
        """Visual tokens + one query (or None) per row -> unit-length embeddings (B, 1536) on the CPU."""
        encoder = self.component("query_encoder")
        with self.devices.use("query_encoder", encoder):
            embeds, mask = encoder(queries)
        module = self.component("predictor")
        with self.devices.use("predictor", module) as device:
            out = module(visual_tokens.to(device), embeds.to(device), mask.to(device))
            return trace("shared_space.predicted", normalize(out).cpu())

    @torch.inference_mode()
    def encode_text(self, texts: list[str], batch_size: int = 16) -> torch.Tensor:
        """Texts -> unit-length embeddings (N, 1536) on the CPU."""
        module = self.component("text_encoder")
        with self.devices.use("text_encoder", module):
            rows = [normalize(module(texts[i : i + batch_size])).cpu() for i in range(0, len(texts), batch_size)]
        return trace("shared_space.text", torch.cat(rows))

    @torch.inference_mode()
    def decode(self, embeddings: torch.Tensor) -> list[str]:
        module: TextDecoder = self.component("text_decoder")
        with self.devices.use("text_decoder", module) as device:
            return module.generate(embeddings.to(device), self.cfg.decoding.max_new_tokens)
