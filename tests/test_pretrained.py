"""Real weights: numerical agreement with independent references, and a semantic sanity check."""

import gc

import pytest
import torch

from vljepa.pipeline.inference import InferencePipeline
from vljepa.pipeline.validation import run_validation
from tests.conftest import REAL
from vljepa.utils.checkpoint_manager import COMPONENTS
from vljepa.utils.config import PROJECT_ROOT, load_config

pytestmark = [pytest.mark.weights, pytest.mark.gpu]
CLIPS = {n: PROJECT_ROOT / "examples" / f"{n}.mp4" for n in ("guitar", "basketball", "cooking", "train")}
TEXTS = {"guitar": "a man is playing a guitar", "basketball": "people are playing basketball",
         "cooking": "someone is cooking food in a pan", "train": "a train arrives at a station"}


@pytest.fixture(autouse=True)
def free_gpu():
    """These tests also build float32 references; 4 GB has no room for leftovers from the previous test."""
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture
def pipe():
    p = InferencePipeline(load_config("configs/local.yaml", ["vision.num_frames=8"]))
    yield p
    for name in COMPONENTS:
        p.model.release(name)


def test_validation_on_real_weights(pipe):
    result = run_validation(pipe, {"image": None, "video": None})
    assert result["passed"], [c for c in result["checks"] if not c["ok"]]
    assert result["components_skipped"] == ["text_decoder"]


def test_vision_encoder_matches_stock_transformers(pipe):
    """Our encoder-only path in fp16 against the unmodified HF model in fp32."""
    from transformers import VJEPA2Model
    x = torch.randn(1, 4, 3, 256, 256, generator=torch.Generator().manual_seed(0))
    ours = pipe.model.encode_vision(x).float().cpu()
    ref = VJEPA2Model.from_pretrained(REAL.backbone_dir("vision_encoder"), dtype=torch.float32).cuda().eval()
    with torch.inference_mode():
        ref_out = ref(pixel_values_videos=x.cuda(), skip_predictor=True).last_hidden_state.cpu()
    assert torch.nn.functional.cosine_similarity(ours, ref_out, dim=-1).min() > 0.99


def test_half_precision_predictor_matches_float32(pipe):
    from vljepa.models.predictor import Predictor
    tokens = torch.randn(1, 64, 1024, generator=torch.Generator().manual_seed(0)) * 2
    half = pipe.model.predict(tokens, ["Describe the video."])
    full = Predictor.load(pipe.checkpoints, torch.float32, "sdpa").cuda()
    embeds, mask = pipe.model.component("query_encoder")(["Describe the video."])
    with torch.inference_mode():
        ref = torch.nn.functional.normalize(full(tokens.cuda(), embeds.cuda(), mask.cuda()), dim=-1).cpu()
    assert float((half * ref).sum()) > 0.999


@pytest.mark.skipif(not all(p.exists() for p in CLIPS.values()), reason="run scripts/download_samples.py first")
def test_retrieval_finds_the_right_clip(pipe):
    """Not a benchmark: four very different scenes. A wiring error would put this at chance (1 in 4)."""
    query = pipe.query_or_default(None)
    videos = torch.stack([pipe._embed(query, video=p) for p in CLIPS.values()])
    texts = pipe.model.encode_text(list(TEXTS.values()))
    assert (texts @ videos.T).argmax(1).tolist() == [0, 1, 2, 3]


def test_runs_with_networking_disabled(monkeypatch, tmp_path, clip):
    import socket

    def blocked(*args, **kwargs):
        raise AssertionError("inference tried to use the network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    p = InferencePipeline(load_config("configs/local.yaml", [f"paths.output_dir={tmp_path}"]))
    result = p.classify(["a dog", "a car"], "{}", p.query_or_default(None), 2, video=clip)
    assert len(result["ranking"]) == 2 and result["semantically_meaningful"]
    assert len(list((tmp_path / "cache").iterdir())) == 1  # candidate embeddings were cached


def test_memory_limit_gives_an_actionable_error():
    from vljepa.utils.device_manager import GpuMemoryError
    p = InferencePipeline(load_config("configs/local.yaml", ["hardware.gpu_memory_limit_gib=0.3"]))
    try:
        with pytest.raises(GpuMemoryError, match="--num-frames"):
            p.model.encode_vision(torch.zeros(1, 4, 3, 256, 256))
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
