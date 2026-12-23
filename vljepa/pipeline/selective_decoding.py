"""When to decode: smoothing and change detection over a stream of embeddings.

Online (causal), for live streams: ``TemporalSmoother`` + ``ChangeDetector``. The paper (Sec. 2) proposes
average pooling and "local window variance exceeds a threshold".

Offline, when the whole stream is available: ``ward_segments``, the procedure the paper evaluates
(Sec. 4.6): agglomerative clustering with temporal connectivity, one decode per segment.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from vljepa.models.projections import normalize
from vljepa.utils.config import Config


class TemporalSmoother:
    def __init__(self, method: str, window: int = 3, alpha: float = 0.5):
        if method not in ("none", "mean", "ema"):
            raise ValueError(f"smoothing must be none, mean or ema, got '{method}'")
        self.method, self.alpha = method, alpha
        self._recent: deque[torch.Tensor] = deque(maxlen=max(1, window))
        self._ema: torch.Tensor | None = None

    def update(self, x: torch.Tensor) -> torch.Tensor:
        if self.method == "none":
            return x
        if self.method == "ema":
            self._ema = x if self._ema is None else self.alpha * x + (1 - self.alpha) * self._ema
            return normalize(self._ema)
        self._recent.append(x)
        return normalize(torch.stack(list(self._recent)).mean(0))

    def reset(self) -> None:
        self._recent.clear()
        self._ema = None


@dataclass
class Decision:
    decode: bool
    score: float  # the detector's change measure for this window
    embedding: torch.Tensor  # smoothed; what the decoder should receive


class SelectiveDecoder:
    """Feeds embeddings through change detection and says when to decode.

    On a detected change both the smoother and the variance window restart, so that the embedding of
    the new segment is not blended with the previous one.
    """

    def __init__(self, cfg: Config, selective: bool):
        s = cfg.streaming
        if s.detector not in ("variance", "cosine"):
            raise ValueError(f"detector must be variance or cosine, got '{s.detector}'")
        self.selective = selective
        self.detector = s.detector
        self.threshold = s.variance_threshold if s.detector == "variance" else s.cosine_threshold
        self.min_interval = s.min_interval_s
        self.smoother = TemporalSmoother(s.smoothing, s.smoothing_window, s.ema_alpha)
        self._window: deque[torch.Tensor] = deque(maxlen=max(2, s.variance_window))
        self._last_decoded: torch.Tensor | None = None
        self._last_time = float("-inf")

    def _score(self, x: torch.Tensor) -> float:
        if self.detector == "variance":
            # Mean squared distance to the window mean, on raw embeddings (smoothing would hide changes).
            window = torch.stack(list(self._window))
            return float(((window - window.mean(0)) ** 2).sum(-1).mean())
        return 0.0 if self._last_decoded is None else float(1 - x @ self._last_decoded)

    def step(self, time_s: float, x: torch.Tensor) -> Decision:
        """x: one unit-length embedding (D,)."""
        self._window.append(x)
        score = self._score(x)
        first = self._last_decoded is None
        changed = score > self.threshold and time_s - self._last_time >= self.min_interval - 1e-6
        if self.selective and changed and not first:
            self.smoother.reset()
            self._window.clear()
            self._window.append(x)
        smoothed = self.smoother.update(x)
        decode = first or changed or not self.selective
        if decode:
            self._last_decoded, self._last_time = smoothed, time_s
        return Decision(decode, score, smoothed)


@dataclass
class Segment:
    start: int
    end: int  # exclusive
    embedding: torch.Tensor  # average-pooled over the segment, unit length

    @property
    def decode_index(self) -> int:
        return (self.start + self.end - 1) // 2


def ward_segments(embeddings: torch.Tensor, num_segments: int) -> list[Segment]:
    """Merge neighbouring windows until num_segments remain, always choosing the merge that increases
    within-segment variance (Ward's criterion) the least."""
    if embeddings.ndim != 2 or len(embeddings) == 0:
        raise ValueError("expected a non-empty (N, D) tensor")
    x = embeddings.double().numpy()
    num_segments = max(1, min(num_segments, len(x)))
    bounds = [(i, i + 1) for i in range(len(x))]
    means = [row for row in x]

    def cost(i: int) -> float:
        a, b = bounds[i][1] - bounds[i][0], bounds[i + 1][1] - bounds[i + 1][0]
        return a * b / (a + b) * float(((means[i] - means[i + 1]) ** 2).sum())

    costs = [cost(i) for i in range(len(x) - 1)]
    while len(bounds) > num_segments:
        i = int(np.argmin(costs))
        a, b = bounds[i][1] - bounds[i][0], bounds[i + 1][1] - bounds[i + 1][0]
        means[i : i + 2] = [(a * means[i] + b * means[i + 1]) / (a + b)]
        bounds[i : i + 2] = [(bounds[i][0], bounds[i + 1][1])]
        costs.pop(i)
        for j in (i - 1, i):
            if 0 <= j < len(costs):
                costs[j] = cost(j)
    return [Segment(s, e, normalize(embeddings[s:e].mean(0))) for s, e in bounds]
