"""Sliding-window video inference: a stream of predicted embeddings, decoded always or selectively."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import torch

from vljepa.models.vl_jepa import VLJEPA
from vljepa.pipeline.selective_decoding import SelectiveDecoder
from vljepa.utils.config import Config
from vljepa.utils.preprocessing import FrameTransform, stream_video

Readout = Callable[[torch.Tensor], dict]  # one smoothed embedding (D,) -> fields for the output record


@dataclass
class StreamEvent:
    index: int
    start_s: float
    end_s: float
    change_score: float
    decoded: bool
    readout: dict | None
    embedding: torch.Tensor  # raw prediction for this window


def run_stream(model: VLJEPA, cfg: Config, transform: FrameTransform, video: str | Path, query: str | None,
               selective: bool, readout: Readout) -> Iterator[StreamEvent]:
    """Lazily yields one event per window, so a live source can be consumed the same way."""
    s = cfg.streaming
    size = cfg.vision.num_frames
    frames: deque[tuple[float, torch.Tensor]] = deque(maxlen=size)
    decoder = SelectiveDecoder(cfg, selective)
    since_last, index = s.stride_frames, 0
    for time_s, frame in stream_video(video, s.sample_fps):
        frames.append((time_s, transform(frame[None])[0]))
        since_last += 1
        if len(frames) < size or since_last < s.stride_frames:
            continue
        since_last = 0
        clip = torch.stack([f for _, f in frames])[None]
        embedding = model.predict(model.encode_vision(clip), [query])[0]
        decision = decoder.step(time_s, embedding)
        yield StreamEvent(index, frames[0][0], time_s, decision.score, decision.decode,
                          readout(decision.embedding) if decision.decode else None, embedding)
        index += 1
    if index == 0:
        raise ValueError(f"{video} is shorter than one window ({size} frames at {s.sample_fps} fps); "
                         "lower vision.num_frames or raise streaming.sample_fps")
