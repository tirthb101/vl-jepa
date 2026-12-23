"""One method per task. Every method first checks that the available weights support the task."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from vljepa.models.vl_jepa import VLJEPA
from vljepa.pipeline.selective_decoding import ward_segments
from vljepa.pipeline.streaming import run_stream
from vljepa.utils.checkpoint_manager import TASK_COMPONENTS, CheckpointManager
from vljepa.utils.config import Config, resolve_path
from vljepa.utils.device_manager import DeviceManager
from vljepa.utils.preprocessing import FrameTransform, find_videos, read_image, read_video

log = logging.getLogger("vljepa")

STRUCTURAL_WARNING = ("ARCHITECTURE VALIDATION: randomly initialized components are allowed in this run. "
                      "Outputs test tensor flow only and carry NO meaning.")


class InferencePipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.checkpoints = CheckpointManager(cfg)
        self.devices = DeviceManager(cfg)
        self.model = VLJEPA(cfg, self.checkpoints, self.devices)
        self.structural = cfg.run_mode == "architecture"
        resize = cfg.vision.resize_shortest_edge
        if resize == "auto":
            resize = self.checkpoints.setting("resize_shortest_edge", 292)
        self.transform = FrameTransform(cfg.vision.image_size, resize)

    # --- shared steps ----------------------------------------------------------------------------
    def _begin(self, task: str) -> dict:
        """Refuse unsupported tasks; otherwise return the header every result carries."""
        if self.structural:
            log.warning(STRUCTURAL_WARNING)
        else:
            self.checkpoints.require(task)
            trained = self.checkpoints.setting("num_frames")
            if task != "features" and trained and trained != self.cfg.vision.num_frames:
                log.info("note: checkpoint was trained with %d frames, running with %d (--num-frames)",
                         trained, self.cfg.vision.num_frames)
        header = {"task": task, "run_mode": self.cfg.run_mode, "semantically_meaningful": not self.structural,
                  "weights": {c: self.checkpoints.source(c).provenance.value for c in TASK_COMPONENTS[task]}}
        if self.structural:
            header["warning"] = STRUCTURAL_WARNING
        return header

    def _pixels(self, *, image: str | None = None, video: str | Path | None = None) -> torch.Tensor:
        n = self.cfg.vision.num_frames
        if (image is None) == (video is None):
            raise ValueError("give exactly one of --image and --video")
        frames = read_image(image, n) if image is not None else read_video(video, n)
        return self.transform(frames)[None]

    def query_or_default(self, query: str | None, query_free: bool = False) -> str | None:
        return None if query_free else query or self.checkpoints.setting("default_query", "Describe the video.")

    def _embed(self, query: str | None, **media) -> torch.Tensor:
        return self.model.predict(self.model.encode_vision(self._pixels(**media)), [query])[0]

    def encode_candidates(self, texts: list[str]) -> torch.Tensor:
        """Y-Encoder embeddings (N, D), cached on disk per checkpoint and exact candidate list."""
        if not texts:
            raise ValueError("no candidate texts given")
        if self.structural:
            return self.model.encode_text(texts)  # random weights: never cache
        key = "\0".join([self.checkpoints.checkpoint_id, str(self.cfg.model.max_target_tokens),
                         str(self.devices.dtype_for("text_encoder")), *texts])
        path = resolve_path(self.cfg.paths.output_dir) / "cache" / f"{hashlib.sha256(key.encode()).hexdigest()[:24]}.safetensors"
        if path.exists():
            log.info("candidate embeddings: cache hit (%s)", path.name)
            return load_file(path)["embeddings"]
        embeddings = self.model.encode_text(texts)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{id(self)}.tmp")
        save_file({"embeddings": embeddings}, temporary)
        temporary.replace(path)  # atomic, so parallel jobs can share the cache
        return embeddings

    @staticmethod
    def _rank(names: list[str], scores: torch.Tensor, top_k: int) -> list[dict]:
        order = scores.argsort(descending=True)[:top_k].tolist()
        return [{"rank": r + 1, "item": names[i], "cosine": round(float(scores[i]), 4)}
                for r, i in enumerate(order)]

    def _text(self, embedding: torch.Tensor) -> dict:
        text = self.model.decode(embedding[None])[0]
        return {"random_weights_output": text} if self.structural else {"text": text}

    # --- tasks -----------------------------------------------------------------------------------
    def features(self, **media) -> tuple[dict, dict[str, torch.Tensor]]:
        """Frozen V-JEPA 2 features. Independent of every VL-JEPA weight."""
        result = self._begin("features")
        tokens = self.model.encode_vision(self._pixels(**media))[0].float().cpu()
        result["visual_tokens_shape"] = list(tokens.shape)
        return result, {"visual_tokens": tokens}

    def embed(self, query: str | None, **media) -> tuple[dict, dict[str, torch.Tensor]]:
        result = self._begin("embed") | {"query": query}
        embedding = self._embed(query, **media)
        result["embedding_shape"] = list(embedding.shape)
        return result, {"embedding": embedding}

    def caption(self, query: str | None, **media) -> dict:
        result = self._begin("caption") | {"query": query}
        return result | self._text(self._embed(query, **media))

    def vqa(self, question: str, candidates: list[str] | None, **media) -> dict:
        """With candidates: nearest answer embedding, as in the paper's evaluation. Without: decode text."""
        if not question:
            raise ValueError("vqa needs --query")
        result = self._begin("vqa_candidates" if candidates else "vqa_open") | {"query": question}
        if not candidates:
            return result | self._text(self._embed(question, **media))
        answers = self.encode_candidates(candidates)
        return result | {"ranking": self._rank(candidates, answers @ self._embed(question, **media), len(candidates))}

    def classify(self, labels: list[str], template: str, query: str | None, top_k: int, **media) -> dict:
        result = self._begin("classify") | {"query": query, "template": template}
        targets = self.encode_candidates([template.format(label) for label in labels])
        return result | {"ranking": self._rank(labels, targets @ self._embed(query, **media), top_k)}

    def retrieve(self, text: str, videos: list[str], query: str | None, top_k: int) -> dict:
        """Rank videos by similarity between their predicted embedding and the encoded search text."""
        if not text:
            raise ValueError("retrieve needs --query (the search text)")
        result = self._begin("retrieve") | {"search_text": text, "captioning_query": query}
        paths = find_videos(videos)
        target = self.encode_candidates([text])[0]
        # All visual tokens first, then all predictions, so sequential mode moves each model once.
        with torch.inference_mode():
            tokens = torch.cat([self.model.encode_vision(self._pixels(video=p)).cpu() for p in paths])
            predicted = torch.cat([self.model.predict(t[None], [query]) for t in tokens])
        return result | {"ranking": self._rank([str(p) for p in paths], predicted @ target, top_k)}

    def stream(self, video: str, query: str | None, selective: bool, candidates: list[str] | None,
               segments: int | None, on_event=None) -> tuple[dict, dict[str, torch.Tensor]]:
        """Readout at each decode point: nearest candidate if given, else the Y-Decoder, else none."""
        result = self._begin("classify" if candidates else "embed")
        result |= {"task": "streaming", "query": query, "decoding": "selective" if selective else "always"}
        if candidates:
            targets = self.encode_candidates(candidates)
            readout = lambda e: self._rank(candidates, targets @ e, 1)[0]  # noqa: E731
            result["readout"] = "nearest candidate text (Y-Encoder)"
        elif self.structural or not self.checkpoints.missing_for("caption"):
            readout = self._text
            result["readout"] = "Y-Decoder"
        else:
            readout = lambda e: {"text": None}  # noqa: E731
            result["readout"] = "none: no trained Y-Decoder; decode points only (use --candidates for labels)"
            log.warning("no trained Y-Decoder: reporting decode points without text")

        events, embeddings = [], []
        for e in run_stream(self.model, self.cfg, self.transform, video, query, selective, readout):
            embeddings.append(e.embedding)
            record = {"window": e.index, "start_s": round(e.start_s, 2), "end_s": round(e.end_s, 2),
                      "change_score": round(e.change_score, 4), "decoded": e.decoded}
            if e.decoded:
                record |= e.readout
            events.append(record)
            if on_event:
                on_event(record)
        stacked = torch.stack(embeddings)
        result |= {"windows": len(events), "decodes": sum(e["decoded"] for e in events), "events": events}
        if segments:
            result["offline_segments"] = [
                {"start_s": events[s.start]["start_s"], "end_s": events[s.end - 1]["end_s"],
                 "decode_window": s.decode_index} | readout(s.embedding)
                for s in ward_segments(stacked, segments)]
        return result, {"embeddings": stacked}
