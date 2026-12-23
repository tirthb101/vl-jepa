"""Knows which weights exist, where each component's weights come from, and what they allow.

On-disk layout below ``paths.checkpoint_dir``:

    facebook--vjepa2-vitl-fpc64-256/      backbone directories, named after the HF repo
    meta-llama--Llama-3.2-1B/             (tokenizer required, model.safetensors optional)
    google--embeddinggemma-300m/          (tokenizer required, model.safetensors optional)
    <vl_jepa_checkpoint>/manifest.json    trained VL-JEPA components + <component>.safetensors
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import torch
from safetensors import safe_open

from vljepa.utils.config import Config, resolve_path

COMPONENTS = ("vision_encoder", "query_encoder", "predictor", "text_encoder", "text_decoder")

# Which components a task needs. The checkpoint manifest must additionally list the task as a capability.
TASK_COMPONENTS = {
    "features": ("vision_encoder",),
    "embed": ("vision_encoder", "query_encoder", "predictor"),
    "classify": ("vision_encoder", "query_encoder", "predictor", "text_encoder"),
    "retrieve": ("vision_encoder", "query_encoder", "predictor", "text_encoder"),
    "vqa_candidates": ("vision_encoder", "query_encoder", "predictor", "text_encoder"),
    "vqa_open": ("vision_encoder", "query_encoder", "predictor", "text_decoder"),
    "caption": ("vision_encoder", "query_encoder", "predictor", "text_decoder"),
}


class Provenance(str, Enum):
    BACKBONE = "official pretrained backbone"
    OFFICIAL = "official VL-JEPA checkpoint"
    COMMUNITY = "community VL-JEPA checkpoint"
    USER = "user-supplied VL-JEPA checkpoint"
    UNTRAINED_INIT = "backbone weights + RANDOM projections (paper's starting point, not trained)"
    RANDOM = "RANDOM initialization"

    @property
    def trained(self) -> bool:
        return self not in (Provenance.UNTRAINED_INIT, Provenance.RANDOM)


class MissingWeightsError(RuntimeError):
    """Pretrained mode was asked for something the available weights cannot do."""


@dataclass
class WeightSource:
    component: str
    provenance: Provenance
    path: Path | None = None
    note: str = ""


class CheckpointManager:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.root = resolve_path(cfg.paths.checkpoint_dir)
        self.manifest: dict | None = None
        self.vl_jepa_dir: Path | None = None
        if cfg.vl_jepa_checkpoint:
            path = Path(cfg.vl_jepa_checkpoint).expanduser()
            path = path if path.is_absolute() else self.root / path
            if (path / "manifest.json").exists():
                self.vl_jepa_dir = path
                self.manifest = json.loads((path / "manifest.json").read_text())

    # --- locations -------------------------------------------------------------------------------
    def backbone_dir(self, key: str) -> Path:
        return self.root / self.cfg.backbones[key].repo.replace("/", "--")

    def backbone_config(self, key: str) -> dict:
        return json.loads(resolve_path(self.cfg.backbones[key].config).read_text())

    def tokenizer_dir(self, key: str) -> Path | None:
        path = self.backbone_dir(key)
        return path if (path / "tokenizer.json").exists() else None

    def setting(self, name: str, default=None):
        """A setting the VL-JEPA checkpoint was trained with (query prompt, frame count, ...)."""
        return (self.manifest or {}).get("training_settings", {}).get(name, default)

    @property
    def checkpoint_id(self) -> str:
        return self.manifest["id"] if self.manifest else "none"

    # --- provenance ------------------------------------------------------------------------------
    def source(self, component: str) -> WeightSource:
        if component == "vision_encoder":
            path = self.backbone_dir("vision_encoder") / "model.safetensors"
            if path.exists():
                return WeightSource(component, Provenance.BACKBONE, path, "frozen in VL-JEPA, used as released")
            return WeightSource(component, Provenance.RANDOM, note="V-JEPA 2 weights not downloaded")

        filename = (self.manifest or {}).get("components", {}).get(component)
        if filename and (self.vl_jepa_dir / filename).exists():
            return WeightSource(component, Provenance[self.manifest["provenance"].upper()],
                                self.vl_jepa_dir / filename, self.manifest["id"])
        if component == "text_decoder":
            return WeightSource(component, Provenance.RANDOM, note="no trained Y-Decoder is available")

        key = "text_encoder" if component == "text_encoder" else "llama"
        path = self.backbone_dir(key) / "model.safetensors"
        if path.exists():
            # The token table is the only part the paper takes from Llama without a new projection.
            kind = Provenance.BACKBONE if component == "query_encoder" else Provenance.UNTRAINED_INIT
            return WeightSource(component, kind, path)
        return WeightSource(component, Provenance.RANDOM, note="neither trained nor backbone weights found")

    def missing_for(self, task: str) -> list[str]:
        """Reasons why ``task`` cannot give meaningful results; empty if it can."""
        problems = []
        for component in TASK_COMPONENTS[task]:
            src = self.source(component)
            if not src.provenance.trained:
                problems.append(f"{component}: {src.provenance.value}" + (f" ({src.note})" if src.note else ""))
        if "query_encoder" in TASK_COMPONENTS[task] and not self.tokenizer_dir("llama"):
            problems.append("query_encoder: Llama-3.2 tokenizer not downloaded")
        if "text_encoder" in TASK_COMPONENTS[task] and not self.tokenizer_dir("text_encoder"):
            problems.append("text_encoder: EmbeddingGemma tokenizer not downloaded")
        if task != "features" and self.manifest and task not in self.manifest["capabilities"]:
            problems.append(f"checkpoint '{self.checkpoint_id}' was not trained for '{task}' "
                            f"(it supports: {', '.join(self.manifest['capabilities'])})")
        return problems

    def require(self, task: str) -> None:
        problems = self.missing_for(task)
        if problems:
            raise MissingWeightsError(
                f"Refusing to run '{task}' in pretrained mode: the output would not be meaningful.\n  - "
                + "\n  - ".join(problems)
                + "\nTo test tensor flow only, add --architecture-validation. See `--mode status` for all weights."
            )

    # --- loading ---------------------------------------------------------------------------------
    @staticmethod
    def read(path: Path, dtype: torch.dtype, rename=None) -> dict[str, torch.Tensor]:
        """Read tensors one at a time. ``rename(key)`` returns the new key, or None to skip the tensor."""
        state = {}
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                new = rename(key) if rename else key
                if new is not None:
                    state[new] = f.get_tensor(key).to(dtype)
        return state
