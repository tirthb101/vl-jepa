"""Tensor shape tracing, enabled by --debug."""

from __future__ import annotations

import logging

import torch

log = logging.getLogger("vljepa")


def trace(stage: str, tensor: torch.Tensor) -> torch.Tensor:
    log.debug("%-34s %-22s %-9s %s", stage, tuple(tensor.shape),
              str(tensor.dtype).removeprefix("torch."), tensor.device)
    return tensor
