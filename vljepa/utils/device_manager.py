"""Decides where each component runs, moves it there, and explains out-of-memory errors."""

from __future__ import annotations

import gc
import logging
from contextlib import contextmanager

import torch
from torch import nn

from vljepa.utils.config import Config

log = logging.getLogger("vljepa")


class GpuMemoryError(RuntimeError):
    """CUDA ran out of memory; the message says what to change."""


class DeviceManager:
    """``use(name, module)`` puts a component on its device for the duration of a block.

    sequential: the component returns to system RAM afterwards, so only one occupies the GPU.
    resident:   the component stays on the GPU.
    """

    def __init__(self, cfg: Config):
        hw = cfg.hardware
        if hw.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(hw.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("hardware.device is 'cuda' but no CUDA device is visible")
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())  # some torch APIs need the index
        if hw.strategy not in ("sequential", "resident"):
            raise ValueError(f"hardware.strategy must be sequential or resident, got '{hw.strategy}'")
        self.strategy = hw.strategy
        self._dtypes = hw.dtype
        self._placement = hw.placement or {}
        if self.device.type == "cuda" and hw.gpu_memory_limit_gib:
            total = torch.cuda.get_device_properties(self.device).total_memory
            torch.cuda.set_per_process_memory_fraction(
                min(1.0, hw.gpu_memory_limit_gib * 2**30 / total), self.device
            )

    def device_for(self, name: str) -> torch.device:
        return torch.device("cpu") if self._placement.get(name) == "cpu" else self.device

    def dtype_for(self, name: str) -> torch.dtype:
        if self.device_for(name).type == "cpu" and name != "query_encoder":
            return torch.float32  # half precision on CPU is slow and only partly supported
        dtype = getattr(torch, self._dtypes.get(name, "float16"))
        if name == "text_encoder" and dtype == torch.float16:
            raise ValueError("EmbeddingGemma does not support float16; use bfloat16 or float32")
        if dtype == torch.bfloat16 and self.device.type == "cuda" and not torch.cuda.is_bf16_supported():
            return torch.float32
        return dtype

    @contextmanager
    def use(self, name: str, module: nn.Module):
        device = self.device_for(name)
        try:
            module.to(device)
            yield device
        except torch.OutOfMemoryError as e:
            module.to("cpu")
            self.empty_cache()
            raise GpuMemoryError(self._explain(name)) from e
        if device.type == "cuda" and self.strategy == "sequential":
            module.to("cpu")
            self.empty_cache()

    def empty_cache(self) -> None:
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _explain(self, name: str) -> str:
        free, total = (x / 2**30 for x in torch.cuda.mem_get_info(self.device))
        hints = ["lower vision.num_frames (--num-frames, must be even)"]
        if self.strategy == "resident":
            hints.append("use hardware.strategy=sequential")
        hints += ["close other programs using the GPU (see nvidia-smi)",
                  f"run this component on the CPU: --set hardware.placement='{{query_encoder: cpu, {name}: cpu}}'"]
        return (f"CUDA out of memory while running '{name}' "
                f"({free:.2f} of {total:.2f} GiB free now). Try, in order:\n  - " + "\n  - ".join(hints))

    def peak_gib(self) -> float | None:
        if self.device.type != "cuda":
            return None
        return torch.cuda.max_memory_allocated(self.device) / 2**30
