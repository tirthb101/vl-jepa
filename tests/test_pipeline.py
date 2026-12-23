"""End-to-end smoke tests on tiny models, and the refusal rules of pretrained mode."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

import main
from vljepa.pipeline.inference import InferencePipeline
from vljepa.pipeline.validation import run_validation
from vljepa.utils.checkpoint_manager import TASK_COMPONENTS, MissingWeightsError
from vljepa.utils.config import load_config
from vljepa.utils.device_manager import DeviceManager, GpuMemoryError
from vljepa.utils.preprocessing import FrameTransform, read_image, read_video, stream_video


@pytest.fixture
def pipe(cfg):
    return InferencePipeline(cfg)


def test_every_mode_runs_in_architecture_validation(pipe, clip, tmp_path):
    image = tmp_path / "i.png"
    Image.new("RGB", (50, 40), "red").save(image)
    v = {"video": clip}
    results = [
        pipe.features(image=image)[0], pipe.features(**v)[0], pipe.embed("q", **v)[0], pipe.embed(None, **v)[0],
        pipe.caption("q", image=image), pipe.caption("q", **v), pipe.vqa("why?", None, **v),
        pipe.vqa("why?", ["yes", "no"], **v), pipe.classify(["a", "b"], "a video of {}", "q", 5, **v),
        pipe.retrieve("text", [str(clip)], "q", 5), pipe.stream(clip, "q", True, None, 2)[0],
        pipe.stream(clip, None, False, ["a", "b"], None)[0],
    ]
    for r in results:
        assert r["semantically_meaningful"] is False and "NO meaning" in r["warning"]
        assert "text" not in r  # random text is only ever reported as random_weights_output
    assert results[-1]["decodes"] == results[-1]["windows"] > 1


def test_validation_mode_passes(pipe):
    result = run_validation(pipe, {"image": None, "video": None})
    assert result["passed"], [c for c in result["checks"] if not c["ok"]]
    assert result["components_skipped"] == []


@pytest.mark.parametrize("task", sorted(TASK_COMPONENTS))
def test_pretrained_mode_refuses_without_weights(cfg, task):
    cfg.run_mode = "pretrained"
    with pytest.raises(MissingWeightsError):
        InferencePipeline(cfg).checkpoints.require(task)


def test_pretrained_model_never_builds_random_components(cfg):
    """Even if a task forgot to call require()."""
    cfg.run_mode = "pretrained"
    with pytest.raises(RuntimeError, match="no trained weights"):
        InferencePipeline(cfg).model.encode_text(["x"])


def test_capability_gate(cfg, ckpt):
    ckpt.manifest = {"id": "x", "provenance": "user", "capabilities": ["embed"], "components": {}}
    assert any("not trained for 'classify'" in p for p in ckpt.missing_for("classify"))


def test_oom_becomes_actionable(cfg):
    d = DeviceManager(cfg)
    d._explain = lambda name: f"hint for {name}"
    with pytest.raises(GpuMemoryError, match="hint for predictor"):
        with d.use("predictor", torch.nn.Linear(1, 1)):
            raise torch.OutOfMemoryError("CUDA out of memory")


def test_float16_text_encoder_is_rejected(cfg):
    cfg.hardware.placement = {}
    cfg.hardware.dtype.text_encoder = "float16"
    d = DeviceManager(cfg)
    d.device = torch.device("cuda")  # only the lookup is exercised
    with pytest.raises(ValueError, match="float16"):
        d.dtype_for("text_encoder")


def test_preprocessing(clip, tmp_path):
    frames = read_video(clip, 4)
    assert frames.shape == (4, 48, 64, 3)
    assert frames[0].mean() < 80 < 170 < frames[-1].mean()  # first and last frame are included
    assert FrameTransform(32, 36)(frames).shape == (4, 3, 32, 32)
    times = [t for t, _ in stream_video(clip, 2.0)]
    np.testing.assert_allclose(times, np.arange(8) / 2, atol=0.051)
    Image.new("RGB", (8, 6)).save(tmp_path / "x.png")
    assert read_image(tmp_path / "x.png", 4).shape == (4, 6, 8, 3)


def test_config_env_and_overrides(monkeypatch):
    monkeypatch.setenv("VLJEPA_CHECKPOINT_DIR", "/scratch/ck")
    cfg = load_config("configs/cluster.yaml", ["vision.num_frames=16"])
    assert cfg.paths.checkpoint_dir == "/scratch/ck" and cfg.vision.num_frames == 16
    with pytest.raises(KeyError):
        load_config("configs/local.yaml", ["vision.nope=1"])


def test_cli_exit_codes(tmp_path, clip, capsys):
    empty = ["--config", "configs/local.yaml", "--set", f"paths.checkpoint_dir={tmp_path}/none",
             "--set", f"paths.output_dir={tmp_path}/out"]
    assert main.main([*empty, "--mode", "caption", "--video", str(clip)]) == 3
    assert "Refusing to run" in capsys.readouterr().err
    assert main.main([*empty, "--mode", "status"]) == 0
    assert main.main([*empty, "--mode", "video-features", "--video", "missing.mp4"]) in (2, 3)
