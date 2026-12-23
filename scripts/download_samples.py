"""Fetch four freely licensed clips from Wikimedia Commons into examples/ and build sample.mp4 from them.

Media stay out of version control; sources and licenses are listed in examples/README.md.
"""

from __future__ import annotations

import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from vljepa.utils.config import PROJECT_ROOT
from vljepa.utils.preprocessing import stream_video

BASE = "https://upload.wikimedia.org/wikipedia/commons/"
CLIPS = {
    "guitar": "1/1a/Pahrump%2C_Nevada_-_Busker_playing_the_guitar.webm",
    "basketball": "7/79/Captain%27s_Cup_3v3_Basketball_Tournament_%28974134%29.webm",
    "cooking": "9/9a/Cooking_Squilla_mantis_with_tomato_sauce.webm",
    "train": "6/63/KRL_Commuterline_train_arriving_at_Sudirman_Station.webm",
}
FPS, SIZE, SCENE_SECONDS = 12, (480, 270), 8


def fetch(url: str, target: Path, attempts: int = 4) -> None:
    """One file at a time, waiting as long as the server asks: Wikimedia limits bursts."""
    request = urllib.request.Request(url, headers={"User-Agent": "vl-jepa-sample-fetch/0.1"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                target.write_bytes(r.read())
            return
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == attempts - 1:
                raise
            header = e.headers.get("Retry-After", "")
            wait = int(header) + 5 if header.isdigit() else 5 * 2**attempt
            print(f"Wikimedia asks clients to slow down; retrying {target.name} in {wait}s", flush=True)
            time.sleep(wait)


def letterbox(frame):
    """Fit into SIZE without distortion, padding with black."""
    scale = min(SIZE[0] / frame.shape[1], SIZE[1] / frame.shape[0])
    w, h = int(frame.shape[1] * scale), int(frame.shape[0] * scale)
    left, top = (SIZE[0] - w) // 2, (SIZE[1] - h) // 2
    return cv2.copyMakeBorder(cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA),
                              top, SIZE[1] - h - top, left, SIZE[0] - w - left, cv2.BORDER_CONSTANT)


def writer(path: Path) -> cv2.VideoWriter:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    if not out.isOpened():
        raise RuntimeError(f"cannot write {path}")
    return out


def main() -> None:
    examples = PROJECT_ROOT / "examples"
    if all((examples / f).exists() for f in [f"{n}.mp4" for n in CLIPS] + ["sample.mp4", "sample.jpg"]):
        print("sample clips already present")
        return
    with tempfile.TemporaryDirectory() as tmp:
        raw = {name: Path(tmp) / f"{name}.webm" for name in CLIPS}
        for name, path in raw.items():
            fetch(BASE + CLIPS[name], path)
            time.sleep(3)
        combined = writer(examples / "sample.mp4")
        for name, path in raw.items():
            single, count = writer(examples / f"{name}.mp4"), 0
            for _, rgb in stream_video(path, FPS):
                frame = letterbox(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                single.write(frame)
                if count < SCENE_SECONDS * FPS:
                    combined.write(frame)
                if name == "guitar" and count == FPS:
                    cv2.imwrite(str(examples / "sample.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                count += 1
            single.release()
            print(f"examples/{name}.mp4  {count / FPS:.1f}s")
        combined.release()
    print(f"examples/sample.mp4  scenes in order: {', '.join(CLIPS)} ({SCENE_SECONDS}s each)")


if __name__ == "__main__":
    main()
