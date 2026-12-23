"""Fast tests use tiny random models on the CPU; tests marked `weights` use the real downloaded ones."""

import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import pytest
import torch

from vljepa.utils.checkpoint_manager import CheckpointManager
from vljepa.utils.config import load_config

VISION = dict(crop_size=32, image_size=32, patch_size=16, tubelet_size=2, frames_per_clip=4, hidden_size=48,
              num_attention_heads=2, num_hidden_layers=2, mlp_ratio=2, pred_hidden_size=24,
              pred_num_attention_heads=2, pred_num_hidden_layers=1)
LLAMA = dict(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=5, num_attention_heads=4,
             num_key_value_heads=2, max_position_embeddings=512)
GEMMA = dict(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
             num_key_value_heads=1, head_dim=16, max_position_embeddings=512, sliding_window=512,
             use_bidirectional_attention=True, pad_token_id=0, layer_types=["sliding_attention", "full_attention"])
DECODER = dict(LLAMA, num_hidden_layers=1, tie_word_embeddings=True, bos_token_id=1, eos_token_id=2, pad_token_id=0)


@pytest.fixture
def cfg(tmp_path):
    """Tiny models, no weights on disk, CPU, architecture mode."""
    cfg = load_config("configs/local.yaml", ["run_mode=architecture", "hardware.device=cpu"])
    for key, conf in dict(vision_encoder=VISION, llama=LLAMA, text_encoder=GEMMA, text_decoder=DECODER).items():
        path = tmp_path / f"{key}.json"
        path.write_text(json.dumps(conf))
        cfg.backbones[key].config = str(path)
    cfg.paths.checkpoint_dir = str(tmp_path / "checkpoints")
    cfg.paths.output_dir = str(tmp_path / "outputs")
    cfg.vision.image_size = 32
    cfg.vision.resize_shortest_edge = 36
    cfg.model.predictor_layers = 2
    cfg.model.shared_dim = 24
    cfg.decoding.max_new_tokens = 4
    return cfg


@pytest.fixture
def ckpt(cfg):
    return CheckpointManager(cfg)


@pytest.fixture
def clip(tmp_path):
    """4 s, 10 fps: 2 s of dark noise, then 2 s of bright noise."""
    path = tmp_path / "clip.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    rng = np.random.default_rng(0)
    for i in range(40):
        out.write((rng.integers(0, 60, (48, 64, 3)) + (0 if i < 20 else 180)).astype(np.uint8))
    out.release()
    return path


REAL = CheckpointManager(load_config("configs/local.yaml"))
HAVE_WEIGHTS = not REAL.missing_for("retrieve")


def pytest_collection_modifyitems(items):
    for item in items:
        if item.get_closest_marker("weights") and not HAVE_WEIGHTS:
            item.add_marker(pytest.mark.skip(reason="run scripts/download_models.py first"))
        if item.get_closest_marker("gpu") and not torch.cuda.is_available():
            item.add_marker(pytest.mark.skip(reason="no CUDA device"))
