"""Images and videos -> normalized pixel tensors (T, 3, H, W)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
VIDEO_SUFFIXES = {".mp4", ".webm", ".mkv", ".avi", ".mov", ".m4v"}


class FrameTransform:
    """Resize the shortest edge, center-crop, normalize with ImageNet statistics."""

    def __init__(self, image_size: int, resize_shortest_edge: int):
        if resize_shortest_edge < image_size:
            raise ValueError("resize_shortest_edge must be at least image_size")
        self.size, self.resize = image_size, resize_shortest_edge

    def __call__(self, frames: np.ndarray) -> torch.Tensor:
        """(T, H, W, 3) uint8 RGB -> (T, 3, size, size) float32."""
        x = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float() / 255
        h, w = x.shape[-2:]
        scale = self.resize / min(h, w)
        new = (max(self.resize, int(h * scale)), max(self.resize, int(w * scale)))
        x = torch.nn.functional.interpolate(x, size=new, mode="bilinear", antialias=True, align_corners=False)
        top, left = (new[0] - self.size) // 2, (new[1] - self.size) // 2
        x = x[..., top : top + self.size, left : left + self.size]
        return (x.clamp(0, 1) - MEAN) / STD


def read_image(path: str | Path, num_frames: int) -> np.ndarray:
    """The image repeated num_frames times: the paper duplicates images to match the video input shape."""
    with Image.open(path) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    return np.repeat(rgb[None], num_frames, axis=0)


def _open(path: str | Path) -> cv2.VideoCapture:
    if not Path(path).is_file():
        raise FileNotFoundError(f"video not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot decode video: {path}")
    return cap


def _count_frames(path: str | Path) -> int:
    """Count by walking the file; container metadata is often missing or wrong."""
    cap, n = _open(path), 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def read_video(path: str | Path, num_frames: int) -> np.ndarray:
    """num_frames RGB frames spread uniformly from the first to the last frame."""
    total = _count_frames(path)
    if total == 0:
        raise ValueError(f"video has no decodable frames: {path}")
    wanted = np.linspace(0, total - 1, num_frames).astype(int)
    cap, picked = _open(path), {}
    needed = set(wanted.tolist())
    for i in range(total):
        if not cap.grab():
            break
        if i in needed:
            ok, frame = cap.retrieve()
            if ok:
                picked[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cap.release()
    if len(picked) != len(needed):
        raise ValueError(f"could only decode {len(picked)} of {len(needed)} requested frames from {path}")
    return np.stack([picked[i] for i in wanted])


def stream_video(path: str | Path, sample_fps: float) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (seconds, RGB frame) at about sample_fps, holding one frame in memory at a time."""
    cap = _open(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 1000 else 30.0
    next_time, i = 0.0, 0
    try:
        while cap.grab():
            t = i / fps
            if t + 1e-6 >= next_time:
                ok, frame = cap.retrieve()
                if ok:
                    yield t, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                next_time += 1 / sample_fps
            i += 1
    finally:
        cap.release()


def find_videos(paths: list[str]) -> list[Path]:
    """Expand directories into the video files they contain."""
    found: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            found += sorted(f for f in p.iterdir() if f.suffix.lower() in VIDEO_SUFFIXES)
        else:
            found.append(p)
    if not found:
        raise FileNotFoundError(f"no videos found in {paths}")
    return found
