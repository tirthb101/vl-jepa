"""Download weights (run on a machine with internet, e.g. a cluster login node).

    uv run python scripts/download_models.py                    # what local.yaml needs
    uv run python scripts/download_models.py --allow-mirrors    # tokenizers from public re-uploads
    uv run python scripts/download_models.py --with-backbones   # also full Llama / EmbeddingGemma weights

Llama and EmbeddingGemma are gated on Hugging Face: accept the license on the model page, then
`uv run hf auth login`. Nothing here is needed at inference time.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import GatedRepoError
from safetensors.torch import save_file

from vljepa.utils.config import load_config, resolve_path

VISION_REVISION = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"]
# Public re-uploads by a third party (Unsloth), used only with --allow-mirrors.
MIRRORS = {"meta-llama/Llama-3.2-1B": "unsloth/Llama-3.2-1B",
           "google/embeddinggemma-300m": "unsloth/embeddinggemma-300m"}

COMMUNITY_REPO = "cun-bjy/open-vljepa"
COMMUNITY_REVISION = "c584d9ef16b869f6c9bc4c1b953be6cb3c051dd4"
COMMUNITY_MANIFEST = {
    "id": f"{COMMUNITY_REPO}@{COMMUNITY_REVISION[:8]}",
    "provenance": "community",
    "description": "Unofficial small-scale re-implementation (CC3M then MSR-VTT). Not Meta's weights and far "
                   "weaker than the paper's model. Not trained for VQA; contains no Y-Decoder.",
    "capabilities": ["embed", "classify", "retrieve"],
    "components": {"query_encoder": "query_encoder.safetensors", "predictor": "predictor.safetensors",
                   "text_encoder": "text_encoder.safetensors"},
    "training_settings": {"num_frames": 8, "resize_shortest_edge": 256, "temperature": 0.07,
                          "default_query": "Describe the video."},
}


def split_community_state(state: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
    """Rename open-vljepa's keys to ours, one dict per component. Unknown keys are an error."""
    rules = [("predictor.embed_tokens.", "query_encoder", "embed_tokens."),
             ("predictor.vis_proj.", "predictor", "visual_projection."),
             ("predictor.out_proj.", "predictor", "output_projection."),
             ("predictor.layers.", "predictor", "layers."),
             ("predictor.norm.", "predictor", "norm."),
             ("y_encoder.projector.", "text_encoder", "projection."),
             ("y_encoder.model.", "text_encoder", "backbone.")]
    parts: dict[str, dict[str, torch.Tensor]] = {"query_encoder": {}, "predictor": {}, "text_encoder": {}}
    for key, tensor in state.items():
        if key.startswith("x_encoder.") or key.endswith("inv_freq"):
            continue  # frozen V-JEPA 2 comes from Meta's repo; rotary tables are recomputed
        for old, component, new in rules:
            if key.startswith(old):
                parts[component][new + key[len(old):]] = tensor.contiguous().clone()
                break
        else:
            raise RuntimeError(f"unexpected key in community checkpoint: {key}")
    return parts


def fetch_community(target: Path) -> None:
    if (target / "manifest.json").exists():
        print(f"  already converted: {target}")
        return
    target.mkdir(parents=True, exist_ok=True)
    raw = Path(hf_hub_download(COMMUNITY_REPO, "best.pt", revision=COMMUNITY_REVISION, local_dir=target / "raw"))
    # weights_only=True: never execute code from a third-party pickle.
    blob = torch.load(raw, map_location="cpu", weights_only=True, mmap=True)
    for component, state in split_community_state(blob["model_state_dict"]).items():
        save_file(state, target / f"{component}.safetensors")
        count = sum(t.numel() for t in state.values())
        print(f"  {component}: {len(state)} tensors, {count / 1e6:.0f}M parameters")
    (target / "manifest.json").write_text(json.dumps(COMMUNITY_MANIFEST, indent=2))
    del blob
    raw.unlink()  # fully represented by the safetensors files above
    print(f"  converted to {target}")


def fetch_gated(repo: str, target: Path, allow_mirrors: bool, with_weights: bool) -> bool:
    """Official repo if we have access, otherwise what is already there, otherwise a mirror if allowed."""
    marker = target / "SOURCE.txt"
    present = marker.read_text().strip() if marker.exists() else None
    complete = (target / "tokenizer.json").exists() and (not with_weights or (target / "model.safetensors").exists())
    try:
        # Ask explicitly: without access, snapshot_download only warns and returns an existing folder,
        # which would let us record the wrong origin.
        HfApi().auth_check(repo)
        source = repo
    except GatedRepoError:
        if present and complete:
            print(f"  {target.name}: already present, from {present}")
            return True
        if not allow_mirrors:
            print(f"  NO ACCESS to {repo}. Accept the license at https://huggingface.co/{repo} and run "
                  "`uv run hf auth login`,\n  or re-run with --allow-mirrors to use a public re-upload "
                  "(the original license still applies).")
            return False
        source = MIRRORS[repo]
    patterns = TOKENIZER_FILES + (["model.safetensors"] if with_weights else [])
    snapshot_download(source, local_dir=target, allow_patterns=patterns, force_download=present not in (None, source))
    marker.write_text(source + "\n")
    print(f"  {target.name}: from {source}")
    return True


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/local.yaml")
    p.add_argument("--only", choices=["vision", "tokenizers", "community"], help="fetch just one group")
    p.add_argument("--allow-mirrors", action="store_true")
    p.add_argument("--with-backbones", action="store_true",
                   help="also fetch full Llama (2.5 GB) and EmbeddingGemma (1.2 GB) weights; only needed "
                        "to build the paper's untrained starting point")
    args = p.parse_args()
    cfg = load_config(args.config)
    root = resolve_path(cfg.paths.checkpoint_dir)
    ok = True

    if args.only in (None, "vision"):
        repo = cfg.backbones.vision_encoder.repo
        print(f"[vision encoder] {repo} (official, 1.3 GB)")
        snapshot_download(repo, revision=VISION_REVISION, local_dir=root / repo.replace("/", "--"),
                          allow_patterns=["config.json", "model.safetensors", "video_preprocessor_config.json"])
    if args.only in (None, "tokenizers"):
        print("[tokenizers]")
        for key in ("llama", "text_encoder"):
            repo = cfg.backbones[key].repo
            ok &= fetch_gated(repo, root / repo.replace("/", "--"), args.allow_mirrors, args.with_backbones)
    if args.only in (None, "community"):
        print(f"[trained VL-JEPA components] {COMMUNITY_REPO} (COMMUNITY, 2.1 GB)")
        fetch_community(root / "open-vljepa-msrvtt")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
