"""Small pieces shared by several components."""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn


def masked_mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Average (B, L, D) over positions where the (B, L) boolean mask is True.

    Sums in float32: adding ~1000 float16 vectors would lose precision or overflow.
    """
    weights = mask.unsqueeze(-1).float()
    return (hidden.float() * weights).sum(1) / weights.sum(1).clamp(min=1.0)


def normalize(x: torch.Tensor) -> torch.Tensor:
    """Unit length in float32. InfoNCE training compares normalized embeddings."""
    return nn.functional.normalize(x.float(), dim=-1)


@contextmanager
def fast_build(dtype: torch.dtype):
    """Create modules in ``dtype`` without spending time on initial values that get overwritten."""
    classes = (nn.Linear, nn.Embedding)
    originals = [c.reset_parameters for c in classes]
    previous = torch.get_default_dtype()
    try:
        for c in classes:
            c.reset_parameters = lambda self: None
        torch.set_default_dtype(dtype)
        yield
    finally:
        torch.set_default_dtype(previous)
        for c, original in zip(classes, originals):
            c.reset_parameters = original


@torch.no_grad()
def random_init_(module: nn.Module, seed: int, std: float = 0.02) -> None:
    """Seeded init for structural tests: matrices ~ N(0, std), biases 0, norm scales untouched."""
    generator = torch.Generator().manual_seed(seed)
    for name, p in module.named_parameters():
        if p.ndim >= 2:
            p.normal_(0.0, std, generator=generator)
        elif name.endswith("bias"):
            p.zero_()


def load_strict(module: nn.Module, state: dict[str, torch.Tensor], allow_missing: tuple[str, ...] = ()) -> None:
    """Load without copying. Any unexpected key, or missing key outside ``allow_missing``, is an error."""
    result = module.load_state_dict(state, strict=False, assign=True)
    missing = [k for k in result.missing_keys if not k.startswith(allow_missing or ("\0",))]
    if missing or result.unexpected_keys:
        raise RuntimeError(f"incompatible checkpoint for {type(module).__name__}: "
                           f"missing={missing[:5]} unexpected={result.unexpected_keys[:5]}")
