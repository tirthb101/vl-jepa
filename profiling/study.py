"""Longer measurements on one GPU, building on profile_run.py. Run through study.sbatch, from the project root.

    python profiling/study.py repeats --out DIR --seed N   the earlier settings again, several rounds in random order
    python profiling/study.py grid    --out DIR            frames x batch x precision, until memory runs out
    python profiling/study.py fixes   --out DIR            possible speedups against the code as shipped
    python profiling/study.py report  --out DIR            collect everything in DIR into study.md and CSV files

Results are saved after every measurement, so a job that dies keeps what it has measured.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from profile_run import (Annotator, GpuSampler, Workload, busy_us, environment, kernels_from_trace,
                         measure, percentile, write_csv)  # also puts the project root on sys.path
from utils.preprocessing import read_video

NETWORKS = ["x_encoder", "predictor", "y_encoder"]


# --- shared ------------------------------------------------------------------------------------------
class Results:
    def __init__(self, args, name: str):
        self.path = args.out / f"{name}.json"
        self.data = {"environment": environment(args), "rows": []}

    def add(self, row: dict) -> None:
        self.data["rows"].append(row)
        self.path.write_text(json.dumps(self.data))


def release(work: Workload | None) -> None:
    if work is not None:
        work.close()
    torch.compiler.reset()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def attempt(label: dict, results: Results, sampler: GpuSampler, fn) -> dict:
    """Run one measurement. A failure is recorded and the rest of the job goes on."""
    try:
        row = label | fn()
        print(f"{label}  p50 {row['model_latency_ms_p50']:.2f} ms  {row['clips_per_s']:.1f} clips/s", flush=True)
    except torch.OutOfMemoryError:
        row = label | {"error": "out of memory"}
    except Exception as e:  # noqa: BLE001 - e.g. a variant torch.compile cannot handle
        row = label | {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    if "error" in row:
        print(f"{label}  {row['error']}", flush=True)
        thread = getattr(sampler, "_thread", None)
        if thread is not None and thread.is_alive():
            sampler.stop()
    results.add(row)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


def timed(work: Workload, sampler: GpuSampler, seconds: float) -> dict:
    """measure(), with fewer stage-by-stage steps when a single step is slow."""
    plain = Annotator(work.cuda)
    work.step(plain, decode=False)
    start = time.perf_counter()
    work.step(plain, decode=False)
    step = time.perf_counter() - start
    return measure(work, sampler, max(3, min(10, int(10 / step))), seconds)


# --- repeats -----------------------------------------------------------------------------------------
def cmd_repeats(args) -> None:
    default = [(8, 1, 4)] + [(f, 1, 4) for f in (2, 4, 16, 32, 64)] + [(8, b, 4) for b in (2, 4, 8, 16, 32)] \
        + [(8, 1, t) for t in (1, 16, 64, 256)]
    groups = {("float16", "sdpa"): default, ("float16", "eager"): [(8, 1, 4)],
              ("bfloat16", "sdpa"): [(8, 1, 4)], ("float32", "sdpa"): [(8, 1, 4)]}
    if args.quick:
        groups = {("float16", "sdpa"): default[:2]}
    order, sampler = random.Random(args.seed), GpuSampler(args.device == "cuda")
    results = Results(args, f"repeats-{args.seed}")
    for repeat in range(args.rounds):
        for dtype, attention in order.sample(list(groups), len(groups)):  # a new model load for each group
            shapes, work = groups[dtype, attention], Workload(args, dtype=dtype, attention=attention)
            for frames, batch, texts in order.sample(shapes, len(shapes)):
                work.set_shape(frames, batch, texts)
                attempt({"seed": args.seed, "round": repeat, "frames": frames, "batch": batch, "texts": texts,
                         "dtype": dtype, "attention": attention}, results, sampler,
                        lambda: timed(work, sampler, args.seconds))
            release(work)


# --- grid --------------------------------------------------------------------------------------------
def cmd_grid(args) -> None:
    all_frames, batches = (2, 4, 8, 16, 32, 64), (1, 2, 4, 8, 16, 32, 64, 128)
    dtypes = ("float16", "bfloat16", "float32")
    if args.quick:
        all_frames, batches, dtypes = (2, 4), (1, 2), ("float16",)
    results, sampler = Results(args, "grid"), GpuSampler(args.device == "cuda")
    for dtype in dtypes:
        work = Workload(args, dtype=dtype, attention="sdpa")
        for frames in all_frames:
            for batch in batches:
                work.set_shape(frames, batch, 4)
                row = attempt({"frames": frames, "batch": batch, "texts": 4, "dtype": dtype}, results, sampler,
                              lambda: timed(work, sampler, args.seconds))
                if "error" in row:  # larger batches would fail too
                    break
        release(work)


# --- fixes -------------------------------------------------------------------------------------------
def cache_positions(work: Workload) -> None:
    """Compute V-JEPA 2's rotary sin/cos tables once. transformers rebuilds the same ones in every layer.

    The tables are built before the encoder runs, never inside it. Built inside compiled code they would be
    an output of a CUDA graph, whose memory the next step overwrites.
    """
    tables: dict = {}

    def table(pos, dim, dtype, device):
        omega = torch.arange(dim // 2, dtype=dtype, device=device)
        omega /= dim / 2.0
        angle = pos.unsqueeze(-1) * (1.0 / 10000**omega)
        return angle.sin().repeat(1, 1, 1, 2), angle.cos().repeat(1, 1, 1, 2)

    encoder = work.model.component("vision_encoder")
    first = encoder.encoder.layer[0].attention
    positions_of, dims = first.get_position_ids, (first.d_dim, first.h_dim, first.w_dim)

    def build_tables(module, inputs):
        pixels, weight = inputs[0], next(module.parameters())
        key = (module.num_tokens(pixels.shape[1], pixels.shape[-1]), weight.dtype)
        if key not in tables:
            positions = positions_of(torch.empty(1, key[0], device=weight.device))
            tables[key] = [table(p, d, weight.dtype, weight.device) for p, d in zip(positions, dims)]

    def patch(attn):
        def get_position_ids(x, masks=None):
            if masks is not None:
                raise NotImplementedError("cached positions cover the full, unmasked sequence only")
            return tables[x.shape[1], x.dtype]

        def apply_rotary_embeddings(qk, positions):
            parts, start = [], 0
            for (sin, cos), dim in zip(positions, dims):
                part = qk[..., start : start + dim]
                start += dim
                even, odd = part.unflatten(-1, (-1, 2)).unbind(-1)
                parts.append(part * cos + torch.stack((-odd, even), dim=-1).flatten(-2) * sin)
            return torch.cat([*parts, qk[..., start:]], dim=-1)

        attn.get_position_ids, attn.apply_rotary_embeddings = get_position_ids, apply_rotary_embeddings

    encoder.register_forward_pre_hook(build_tables)
    for layer in encoder.encoder.layer:
        patch(layer.attention)


def cache_texts(work: Workload) -> None:
    """Encode each list of candidate texts once and reuse the result."""
    encoder, seen = work.model.component("text_encoder"), {}
    original = encoder.forward

    def forward(texts):
        key = tuple(texts)
        if key not in seen:
            seen[key] = original(texts).clone()
        return seen[key]

    encoder.forward = forward


def compile_networks(work: Workload, mode: str) -> None:
    work.model.component("vision_encoder").encoder.compile(mode=mode)
    work.model.component("text_encoder").backbone.compile(mode=mode)
    for layer in work.model.component("predictor").layers:
        layer.compile(mode=mode)
    if mode == "reduce-overhead":  # CUDA graphs reuse their output memory, so say where each step starts
        work.model.component("vision_encoder").register_forward_pre_hook(
            lambda *_: torch.compiler.cudagraph_mark_step_begin())


VARIANTS = {
    "as shipped": [],
    "position tables once": [cache_positions],
    "cached texts": [cache_texts],
    "torch.compile": [lambda w: compile_networks(w, "default")],
    "torch.compile + CUDA graphs": [lambda w: compile_networks(w, "reduce-overhead")],
    "position tables once + torch.compile": [cache_positions, lambda w: compile_networks(w, "default")],
    "all three, with CUDA graphs": [cache_positions, cache_texts, lambda w: compile_networks(w, "reduce-overhead")],
}


def count_kernels(work: Workload, path: Path, steps: int = 3) -> dict:
    """GPU launches and busy time per clip and stage, from a short PyTorch profiler trace."""
    if not work.cuda:
        return {}
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            work.step(Annotator(True, record=True), decode=False)
        work.sync()
    prof.export_chrome_trace(str(path))
    rows = kernels_from_trace(json.loads(path.read_text())["traceEvents"])
    path.unlink()
    out = {}
    for stage in NETWORKS:
        mine = [r for r in rows if r["stage"] == stage]
        out[stage] = {"kernels": round(len(mine) / steps), "busy_ms": busy_us(mine) / 1e3 / steps}
    return out


def read_video_single_pass(path, num_frames: int) -> np.ndarray:
    """read_video without its first pass over the file, which only counts frames.

    The container's own frame count can be wrong, so it is checked by reading to the end. If it is wrong,
    fall back to read_video. The result is always the same.
    """
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = np.linspace(0, max(total, 1) - 1, num_frames).astype(int)
    needed, picked, seen = set(wanted.tolist()), {}, 0
    while cap.grab():
        if seen in needed:
            ok, frame = cap.retrieve()
            if ok:
                picked[seen] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        seen += 1
    cap.release()
    if seen != total or len(picked) != len(needed):
        return read_video(path, num_frames)
    return np.stack([picked[i] for i in wanted])


def measure_decoding(args, results: Results) -> None:
    readers = {"two passes (as shipped)": read_video, "one pass": read_video_single_pass}
    frames = {name: read(args.video, 8) for name, read in readers.items()}
    same = np.array_equal(*frames.values())
    times: dict[str, list[float]] = defaultdict(list)
    for _ in range(3 if args.quick else 50):
        for name, read in readers.items():  # alternating, so that a busy moment affects both
            start = time.perf_counter()
            read(args.video, 8)
            times[name].append((time.perf_counter() - start) * 1e3)
    cap = cv2.VideoCapture(str(args.video))
    info = {"video_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), "video_fps": cap.get(cv2.CAP_PROP_FPS),
            "size": f"{int(cap.get(3))}x{int(cap.get(4))}"}
    cap.release()
    for name, values in times.items():
        results.add({"kind": "decode", "variant": name, "ms_p50": percentile(values, 0.5),
                     "ms_p95": percentile(values, 0.95), "identical_frames": same, **info})
        print(f"decode, {name}: {percentile(values, 0.5):.1f} ms", flush=True)


def cmd_fixes(args) -> None:
    results, sampler = Results(args, "fixes"), GpuSampler(args.device == "cuda")
    measure_decoding(args, results)
    shapes = [(8, 1), (8, 8)] if args.quick else [(8, 1), (8, 8), (32, 1), (64, 1)]
    if args.quick:
        shapes = shapes[:1]
    order = random.Random(args.seed)

    def prepare(work, variant, frames, batch):
        for change in VARIANTS[variant]:
            change(work)
        work.set_shape(frames, batch, 4)

    def run(work, variant, frames, batch, reference):
        prepare(work, variant, frames, batch)
        plain = Annotator(work.cuda)
        start = time.perf_counter()
        work.step(plain, decode=True)
        first = time.perf_counter() - start  # includes compilation
        for _ in range(3):
            scores = work.step(plain, decode=False)
        row = {"first_step_s": first} | timed(work, sampler, args.seconds)
        row["max_score_change"] = (scores.float() - reference[frames, batch]).abs().max().item()
        return row

    # The scores of the code as shipped, to check that no change alters the answers.
    work, reference = Workload(args), {}
    for frames, batch in shapes:
        work.set_shape(frames, batch, 4)
        reference[frames, batch] = work.step(Annotator(work.cuda)).float()
    release(work)
    for repeat in range(args.rounds):
        cases = [(v, *s) for v in args.variants for s in shapes]
        for variant, frames, batch in order.sample(cases, len(cases)):
            work = Workload(args)  # fresh, so that no change or compiled code carries over
            attempt({"kind": "model", "round": repeat, "variant": variant, "frames": frames, "batch": batch},
                    results, sampler, lambda: run(work, variant, frames, batch, reference))
            release(work)
    # Kernels are counted after all timing: once PyTorch's profiler has run, every later launch in the process is slower.
    for variant, frames, batch in [(v, *s) for v in args.variants for s in shapes] if work.cuda else []:
        work, label = Workload(args), {"kind": "kernels", "variant": variant, "frames": frames, "batch": batch}
        try:
            prepare(work, variant, frames, batch)
            for _ in range(4):
                work.step(Annotator(work.cuda), decode=False)
            results.add(label | {"kernels": count_kernels(work, args.out / "trace-fixes.json")})
        except Exception as e:  # noqa: BLE001 - the timings are saved already
            print(f"{label}  {type(e).__name__}: {str(e)[:300]}", flush=True)
        release(work)


# --- report ------------------------------------------------------------------------------------------
def load(out: Path, pattern: str) -> list[dict]:
    return [r for f in sorted(out.glob(pattern)) for r in json.loads(f.read_text())["rows"]]


def table(rows: list[dict]) -> str:
    def cell(v):
        return "" if v is None else f"{v:.2f}" if isinstance(v, float) else str(v)

    head = list(rows[0])
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(cell(r.get(h)) for h in head) + " |" for r in rows])


def summarise(rows: list[dict], keys: list[str]) -> list[dict]:
    """One line per setting. The spread is between runs; the slowest 1% is over all clips of all runs."""
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for key, group in groups.items():
        good = [r for r in group if "error" not in r]
        line = dict(zip(keys, key)) | {"runs": len(good)}
        if not good:
            out.append(line | {"error": group[0]["error"]})
            continue
        p50 = [r["model_latency_ms_p50"] for r in good]
        middle = lambda f: statistics.median(f(r) for r in good)  # noqa: E731
        line["p50 ms"] = statistics.median(p50)
        if len(good) > 1:
            line |= {"lowest": min(p50), "highest": max(p50), "spread %": 100 * (max(p50) - min(p50)) / line["p50 ms"]}
        line |= {"p99 ms": percentile([x for r in good for x in r["latency_samples_ms"]], 0.99),
                 "clips/s": middle(lambda r: r["clips_per_s"])}
        line |= {f"{s} ms": middle(lambda r: r["stage_ms"][s]) for s in NETWORKS}
        if all("joules_per_clip" in r for r in good):
            line |= {"W": middle(lambda r: r["gpu"]["power_w"]), "MHz": middle(lambda r: r["gpu"]["sm_clock_mhz"]),
                     "J/clip": middle(lambda r: r["joules_per_clip"])}
        if "peak_allocated_mib" in good[0]:
            line["peak MiB"] = max(r["peak_allocated_mib"] for r in good)
        out.append(line)
    columns = list(dict.fromkeys(k for r in out for k in r))
    return [{c: r.get(c) for c in columns} for r in out]


def cmd_report(args) -> None:
    parts = ["# Profiling study", "Times are per batch and leave out video decoding, unless a table says otherwise."]

    def section(title, note, rows, name):
        write_csv(args.out / f"{name}.csv", rows)
        parts.append(f"## {title}\n\n{note}\n\n{table(rows)}")

    if rows := load(args.out, "repeats-*.json"):
        lines = summarise(rows, ["dtype", "attention", "frames", "batch", "texts"])
        lines.sort(key=lambda r: (r["dtype"] != "float16", r["attention"] != "sdpa", r["dtype"], r["frames"], r["batch"],
                                  r["texts"]))
        section("Repeats", f"{len({r['seed'] for r in rows})} separate processes, settings in random order. "
                "Spread: highest minus lowest run, as a share of the median.", lines, "repeats")
    if rows := load(args.out, "grid.json"):
        section("Frames, batch size and precision", "One run per cell. A batch size that ran out of memory ends its row.",
                summarise(rows, ["dtype", "frames", "batch"]), "grid")
        good = [r for r in rows if "error" not in r]
        best = [max((r for r in good if (r["dtype"], r["frames"]) == key), key=lambda r: r["clips_per_s"])
                for key in dict.fromkeys((r["dtype"], r["frames"]) for r in good)]
        section("Best throughput for each clip length", "The batch size with the most clips per second.",
                [{"dtype": r["dtype"], "frames": r["frames"], "batch": r["batch"], "clips/s": r["clips_per_s"],
                  "J/clip": r.get("joules_per_clip"), "peak MiB": r.get("peak_allocated_mib")} for r in best],
                "grid_best")
    rows = load(args.out, "fixes.json")
    if decode := [r for r in rows if r["kind"] == "decode"]:
        section("Video decoding on the CPU", "8 frames from the sample video.", decode, "fixes_decode")
    if model := [r for r in rows if r["kind"] == "model"]:
        lines = summarise(model, ["frames", "batch", "variant"])
        baseline = {(r["frames"], r["batch"]): r.get("p50 ms") for r in lines if r["variant"] == "as shipped"}
        counted = {(r["frames"], r["batch"], r["variant"]): r["kernels"] for r in rows if r["kind"] == "kernels"}
        for line in lines:
            group = [r for r in model if "error" not in r
                     and all(r[k] == line[k] for k in ("frames", "batch", "variant"))]
            base = baseline.get((line["frames"], line["batch"]))
            line["speedup"] = base / line["p50 ms"] if base and line.get("p50 ms") else None
            if group:
                line["first step s"] = max(r["first_step_s"] for r in group)
                line["max score change"] = f"{max(r['max_score_change'] for r in group):.1e}"
                kernels = counted.get((line["frames"], line["batch"], line["variant"]), {})
                for stage in kernels:
                    line[f"{stage} launches"] = kernels[stage]["kernels"]
                    line[f"{stage} busy ms"] = kernels[stage]["busy_ms"]
        lines.sort(key=lambda r: (r["frames"], r["batch"], list(VARIANTS).index(r["variant"])))
        columns = list(dict.fromkeys(k for r in lines for k in r))
        section("Possible speedups", "Speedup is against the code as shipped at the same size. "
                "Max score change: largest difference in any similarity score. First step: the slowest, which includes compiling.",
                [{c: r.get(c) for c in columns} for r in lines], "fixes_model")
    text = "\n\n".join(parts) + "\n"
    (args.out / "study.md").write_text(text)
    print(text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["repeats", "grid", "fixes", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", default="configs/cluster.yaml")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--video", default="examples/sample.mp4")
    p.add_argument("--seconds", type=float, default=20.0, help="length of each free-running measurement")
    p.add_argument("--rounds", type=int, default=3, help="repeats, fixes: times to go through every setting")
    p.add_argument("--seed", type=int, default=1, help="order of the settings; names the output of repeats")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS), metavar="NAME",
                   help="fixes: only these versions; keep 'as shipped', which the speedups are measured against")
    p.add_argument("--quick", action="store_true", help="a few small settings, to test the script")
    p.add_argument("--architecture-validation", action="store_true", help="random weights; timing only")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(format="%(message)s", stream=sys.stderr, level=logging.WARNING)
    {"repeats": cmd_repeats, "grid": cmd_grid, "fixes": cmd_fixes, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
