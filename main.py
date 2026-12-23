"""VL-JEPA inference command line. See README.md for one example per mode."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # inference only reads local files

import torch
from safetensors.torch import save_file

from vljepa.pipeline.inference import InferencePipeline
from vljepa.pipeline.validation import run_validation
from vljepa.utils.checkpoint_manager import COMPONENTS, TASK_COMPONENTS, MissingWeightsError
from vljepa.utils.config import load_config, resolve_path
from vljepa.utils.device_manager import GpuMemoryError

MODES = ["status", "validate", "image-features", "video-features", "embed", "caption", "vqa", "classify",
         "retrieve", "streaming"]
log = logging.getLogger("vljepa")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/local.yaml")
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--image")
    p.add_argument("--video", nargs="+", help="a video; for retrieve: several videos and/or directories")
    p.add_argument("--query", help="question, captioning prompt, or (retrieve) the search text")
    p.add_argument("--query-free", action="store_true", help="give the predictor visual tokens only")
    p.add_argument("--candidates", nargs="+", help="candidate answers / labels, or @file with one per line")
    p.add_argument("--template", default="{}", help="label template for classify, e.g. 'a video of {}'")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--num-frames", type=int)
    p.add_argument("--selective-decoding", action="store_true", help="streaming: decode only on change")
    p.add_argument("--segments", type=int, help="streaming: also segment offline into N parts (paper Sec. 4.6)")
    p.add_argument("--architecture-validation", action="store_true",
                   help="allow random weights for missing components; outputs are meaningless")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    p.add_argument("--output", help="JSON result path (default: <output_dir>/<mode>-<time>.json)")
    p.add_argument("--debug", action="store_true", help="print every intermediate tensor shape")
    return p.parse_args(argv)


def read_candidates(values: list[str] | None) -> list[str] | None:
    if values and len(values) == 1 and values[0].startswith("@"):
        return [line.strip() for line in Path(values[0][1:]).read_text().splitlines() if line.strip()]
    return values


def print_status(pipe: InferencePipeline) -> None:
    ck = pipe.checkpoints
    print(f"checkpoint dir: {ck.root}\nVL-JEPA checkpoint: {ck.checkpoint_id}\n\nComponents")
    for name in COMPONENTS:
        src = ck.source(name)
        print(f"  [{'ok' if src.provenance.trained else '--'}] {name:<15} {src.provenance.value}"
              + (f" ({src.note})" if src.note else ""))
    for key in ("llama", "text_encoder"):
        path = ck.tokenizer_dir(key)
        origin = (path / "SOURCE.txt") if path else None
        shown = origin.read_text().strip() if origin and origin.exists() else ("present" if path else "MISSING")
        print(f"  [{'ok' if path else '--'}] {key + ' tokenizer':<23} {shown}")
    print("\nTasks in pretrained mode")
    for task in TASK_COMPONENTS:
        problems = ck.missing_for(task)
        print(f"  [{'--' if problems else 'ok'}] {task:<15} {'; '.join(problems)}")


def run(args: argparse.Namespace) -> tuple[dict | None, dict[str, torch.Tensor]]:
    overrides = list(args.set)
    if args.num_frames is not None:
        overrides.append(f"vision.num_frames={args.num_frames}")
    if args.architecture_validation:
        overrides.append("run_mode=architecture")
    cfg = load_config(args.config, overrides)
    args.output_dir = resolve_path(cfg.paths.output_dir)
    pipe = InferencePipeline(cfg)
    if args.mode == "status":
        print_status(pipe)
        return None, {}

    candidates = read_candidates(args.candidates)
    video = args.video[0] if args.video else None
    if args.mode != "retrieve" and args.video and len(args.video) > 1:
        raise ValueError(f"--mode {args.mode} takes one --video")
    media = {"image": args.image, "video": video}
    query = pipe.query_or_default(args.query, args.query_free)
    tensors: dict[str, torch.Tensor] = {}

    match args.mode:
        case "validate":
            result = run_validation(pipe, media)
        case "image-features":
            result, tensors = pipe.features(image=args.image)
        case "video-features":
            result, tensors = pipe.features(video=video)
        case "embed":
            result, tensors = pipe.embed(query, **media)
        case "caption":
            result = pipe.caption(query, **media)
        case "vqa":
            result = pipe.vqa(args.query, candidates, **media)
        case "classify":
            if not candidates:
                raise ValueError("classify needs --candidates")
            result = pipe.classify(candidates, args.template, query, args.top_k, **media)
        case "retrieve":
            if not args.video:
                raise ValueError("retrieve needs --video")
            # --query is the search text here; the videos are embedded with the captioning prompt.
            prompt = pipe.query_or_default(None, args.query_free)
            result = pipe.retrieve(args.query, args.video, prompt, args.top_k)
        case "streaming":
            if not video:
                raise ValueError("streaming needs --video")
            result, tensors = pipe.stream(
                video, query, args.selective_decoding or cfg.streaming.selective, candidates, args.segments,
                on_event=lambda r: print(json.dumps(r), flush=True))
    peak = pipe.devices.peak_gib()
    if peak is not None:
        log.info("peak GPU memory: %.2f GiB", peak)
    return result, tensors


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(format="%(message)s", stream=sys.stderr, level=logging.WARNING)
    log.setLevel(logging.DEBUG if args.debug else logging.INFO)
    try:
        result, tensors = run(args)
    except (MissingWeightsError, GpuMemoryError) as e:
        print(f"\n{e}", file=sys.stderr)
        return 3
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if result is None:
        return 0
    out = Path(args.output) if args.output else args.output_dir / f"{args.mode}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if tensors:
        path = out.with_suffix(".safetensors")
        save_file({k: v.contiguous() for k, v in tensors.items()}, path)
        result["tensors_file"] = str(path)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in result.items() if k != "events"}, indent=2, ensure_ascii=False))
    print(f"saved: {out}", file=sys.stderr)
    return 1 if result.get("passed") is False else 0


if __name__ == "__main__":
    sys.exit(main())
