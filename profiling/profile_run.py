"""Profile the inference pipeline on one GPU. Run through profile.sbatch, from the project root.

    python profiling/profile_run.py sweep  --out DIR   time, memory, power per stage; frame/batch/dtype sweeps
    python profiling/profile_run.py trace  --out DIR   PyTorch profiler: every kernel, by stage and layer
    python profiling/profile_run.py loop   --out DIR   plain NVTX-annotated iterations, to run under nsys or ncu
    python profiling/profile_run.py report --out DIR   collect everything in DIR into report.md
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import statistics
import subprocess
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import torch

from common import (GPU_STAGES, STAGES, Annotator, GpuSampler, Workload, busy_us, environment, kernels_from_trace,
                    measure, table, transformer_layers, write_csv)


# --- sweep -------------------------------------------------------------------------------------------
def attention_flops(query, key, value, *args, out_shape=None, **kwargs) -> int:
    """PyTorch's own formula rejects grouped-query attention, which the predictor uses: 8 key/value heads
    shared by 32 query heads. The arithmetic is the same as with every key/value head repeated."""
    from torch.utils.flop_counter import sdpa_flop_count
    batch, heads = query[:2]
    return sdpa_flop_count(query, (batch, heads, *key[2:]), (batch, heads, *value[2:]))


def count_flops(work: Workload) -> dict:
    """GFLOP per stage. Extra information only, so a failure here must not lose the measurements."""
    from torch.utils.flop_counter import FlopCounterMode

    formulas = {getattr(torch.ops.aten, f"_scaled_dot_product_{kind}"): attention_flops
                for kind in ("flash_attention", "efficient_attention", "cudnn_attention", "flash_attention_for_cpu")}

    class PerStage(Annotator):
        def __init__(self, cuda):
            super().__init__(cuda)
            self.flops: dict[str, int] = {}

        @contextmanager
        def stage(self, name):
            with FlopCounterMode(display=False, custom_mapping=formulas) as counter:
                yield
            self.flops[name] = counter.get_total_flops()

    ann = PerStage(work.cuda)
    try:
        work.step(ann)
    except Exception as e:
        print(f"FLOP counting failed, continuing without it: {type(e).__name__}: {e}", flush=True)
        return {}
    return {k: v / 1e9 for k, v in ann.flops.items() if v}


def cmd_sweep(args) -> None:
    sampler = GpuSampler(args.device == "cuda")
    if args.device == "cuda" and sampler.dcgm is None:
        print("DCGM: could not match this GPU, continuing with nvidia-smi only", flush=True)
    shapes = [("baseline", 8, 1, 4)]
    if not args.quick:
        shapes += [("frames", f, 1, 4) for f in (2, 4, 16, 32, 64)]
        shapes += [("batch", 8, b, 4) for b in (2, 4, 8, 16, 32)]
        shapes += [("texts", 8, 1, t) for t in (1, 16, 64, 256)]
    result: dict = {"environment": environment(args), "rows": []}

    def record(work, sweep, frames, batch, texts, **extra):
        label = {"sweep": sweep, "frames": frames, "batch": batch, "texts": texts, **extra}
        try:
            work.set_shape(frames, batch, texts)
            row = label | measure(work, sampler, args.iters, args.seconds) | {"gflops": count_flops(work)}
            print(f"{label}  p50 {row['model_latency_ms_p50']:.2f} ms  {row['clips_per_s']:.1f} clips/s", flush=True)
        except torch.OutOfMemoryError as e:
            row = label | {"error": f"out of memory: {str(e)[:200]}"}
            print(f"{label}  OUT OF MEMORY", flush=True)
        result["rows"].append(row)
        if work.cuda:
            torch.cuda.empty_cache()
        (args.out / "sweep.json").write_text(json.dumps(result, indent=2))  # keep what we have if the job dies

    work = Workload(args)
    result["load"] = work.load_stats
    for shape in shapes:
        record(work, *shape)
    work.close()
    if not args.quick:
        # sdpa + float16 is the baseline above. "eager" is the plain matmul/softmax attention.
        for dtype, attention in [("float16", "eager"), ("bfloat16", "sdpa"), ("float32", "sdpa")]:
            work = Workload(args, dtype=dtype, attention=attention)
            record(work, "precision_attention", 8, 1, 4, dtype=dtype, attention=attention)
            work.close()


# --- PyTorch profiler --------------------------------------------------------------------------------
def aggregate(rows: list[dict], keys: list[str], steps: int) -> list[dict]:
    groups: dict = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r["us"])
    total = sum(r["us"] for r in rows) or 1
    table = [dict(zip(keys, k)) | {"calls_per_step": round(len(v) / steps, 1), "us_per_step": round(sum(v) / steps, 2),
                                   "mean_us": round(statistics.fmean(v), 2), "max_us": round(max(v), 2),
                                   "share_pct": round(100 * sum(v) / total, 2)} for k, v in groups.items()]
    return sorted(table, key=lambda r: -r["us_per_step"])


def cmd_trace(args) -> None:
    from torch.profiler import ProfilerActivity, profile

    work = Workload(args, frames=args.frames, batch=args.batch)
    for _ in range(3):
        work.step(Annotator(work.cuda))
    ann = Annotator(work.cuda, record=True)
    handles = ann.hook_layers(work.model)
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if work.cuda else [])
    steps = 5
    with profile(activities=activities) as prof:
        for _ in range(steps):
            work.step(ann)
        work.sync()
    trace_path = args.out / "torch_trace.json"
    prof.export_chrome_trace(str(trace_path))
    sort = "self_device_time_total" if work.cuda else "self_cpu_time_total"
    (args.out / "torch_ops.txt").write_text(prof.key_averages().table(sort_by=sort, row_limit=60))

    rows = kernels_from_trace(json.loads(trace_path.read_text())["traceEvents"])
    subprocess.run(["gzip", "-f", str(trace_path)], check=False)
    write_csv(args.out / "kernels.csv", aggregate(rows, ["stage", "kind", "name"], steps))
    write_csv(args.out / "kernels_by_block.csv", aggregate(rows, ["stage", "block"], steps))
    write_csv(args.out / "kernels_by_layer.csv",
              sorted(aggregate([r for r in rows if r["layer"]], ["stage", "layer"], steps),
                     key=lambda r: (r["stage"], r["layer"])))
    # How long the GPU sits idle between kernels inside each stage: launch overhead, not compute.
    idle = []
    for stage in GPU_STAGES:
        mine = [r for r in rows if r["stage"] == stage]
        if mine:
            # Sum over steps of (last end - first start); a new step starts after a gap longer than any stage.
            mine.sort(key=lambda r: r["ts"])
            per_step = len(mine) // steps
            span = sum(chunk[-1]["ts"] + chunk[-1]["us"] - chunk[0]["ts"]
                       for chunk in (mine[i * per_step : (i + 1) * per_step] for i in range(steps)))
            busy = busy_us(mine)
            idle.append({"stage": stage, "gpu_ops_per_step": per_step, "span_us": round(span / steps, 1),
                         "busy_us": round(busy / steps, 1), "gpu_busy_pct": round(100 * busy / span, 1)})
    write_csv(args.out / "gpu_idle.csv", idle)
    for h in handles:
        h.remove()

    if work.cuda:
        # Every allocation with its stack; open memory_snapshot.pickle at https://pytorch.org/memory_viz
        torch.cuda.memory._record_memory_history(max_entries=100_000)
        for _ in range(2):
            work.step(Annotator(work.cuda), decode=False)
        torch.cuda.memory._dump_snapshot(str(args.out / "memory_snapshot.pickle"))
        torch.cuda.memory._record_memory_history(enabled=None)
    print(f"trace: {len(rows)} GPU operations in {steps} steps", flush=True)


# --- target for nsys and ncu -------------------------------------------------------------------------
def cmd_loop(args) -> None:
    """--region step: capture whole steps. --region layer: only the middle block of each model.

    Hardware counters need each kernel replayed many times, and the blocks of a model are identical, so
    ncu uses one block per model.
    """
    work = Workload(args)
    for _ in range(5):
        work.step(Annotator(work.cuda))
    ann = Annotator(work.cuda, nvtx=True)
    ann.hook_layers(work.model)
    work.sync()

    def switch(on: bool) -> None:
        work.sync()
        if work.cuda:
            (torch.cuda.profiler.start if on else torch.cuda.profiler.stop)()

    if args.region == "layer":
        for layers in transformer_layers(work.model).values():
            middle = layers[len(layers) // 2]
            middle.register_forward_pre_hook(lambda m, a: switch(True), prepend=True)
            middle.register_forward_hook(lambda m, a, o: switch(False))
        work.step(ann)
    else:
        switch(True)
        for i in range(args.iters):
            ann.push(f"step.{i}")
            work.step(ann)
            ann.pop()
        switch(False)
    print("loop: done", flush=True)


# --- report ------------------------------------------------------------------------------------------
def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def short(name: str, width: int = 90) -> str:
    return name if len(name) <= width else name[: width - 3] + "..."


def ncu_section(path: Path) -> str | None:
    """Per-kernel counters from `ncu --import X --csv --page raw`; the second line holds units."""
    if not path.exists():
        return None
    lines = path.read_text(errors="replace").splitlines()
    head = next((i for i, line in enumerate(lines) if line.startswith('"ID"')), None)
    if head is None:
        return None
    rows = list(csv.DictReader(lines[head:]))[1:]
    wanted = {"time us": "gpu__time_duration.sum",
              "SM %": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
              "memory %": "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
              "L2 hit %": "lts__t_sectors_srcunit_tex_lookup_hit.sum.pct_of_peak_sustained_elapsed",
              "occupancy %": "sm__warps_active.avg.pct_of_peak_sustained_active"}
    present = {k: v for k, v in wanted.items() if rows and v in rows[0]}
    if "time us" not in present:
        return None

    def number(text):
        try:
            return float(text.replace(",", ""))
        except (ValueError, AttributeError):
            return None

    groups: dict = defaultdict(list)
    for r in rows:
        groups[r.get("Kernel Name", "?")].append(r)
    out = []
    for name, members in groups.items():
        times = [number(m[present["time us"]]) or 0 for m in members]
        line = [short(name), len(members), sum(times) / 1e3]  # --csv prints base units: ns
        for label, metric in present.items():
            if label != "time us":
                pairs = [(number(m[metric]), t) for m, t in zip(members, times) if number(m[metric]) is not None]
                weight = sum(t for _, t in pairs)
                line.append(sum(v * t for v, t in pairs) / weight if weight else None)
        out.append(line)
    out.sort(key=lambda r: -r[2])
    return table(["kernel", "calls", *present], out[:20])


def cmd_report(args) -> None:
    parts = ["# Inference profile"]
    path = args.out / "sweep.json"
    if path.exists():
        data = json.loads(path.read_text())
        parts.append("`" + json.dumps(data["environment"]) + "`")
        parts.append("## Weights\n\n" + table(
            ["component", "device", "dtype", "params M", "weights MiB", "read s", "to device s"],
            [[n, s["device"], s["dtype"], s["params_m"], s["weights_mib"], s["read_s"], s["move_to_gpu_s"]]
             for n, s in data["load"].items()]))
        good = [r for r in data["rows"] if "error" not in r]
        if good:
            base = good[0]
            total = sum(base["stage_ms"].values())
            rows = []
            for s in STAGES:
                ms, mem = base["stage_ms"][s], base["stage_memory"].get(s)
                flops = base["gflops"].get(s)
                rows.append([s, ms, 100 * ms / total, flops, flops / ms if flops else None,
                             mem and mem["peak_mib"], mem and mem["peak_mib"] - mem["before_mib"]])
            parts.append(f"## Stages at {base['frames']} frames, batch {base['batch']}, {base['texts']} texts\n\n" + table(
                ["stage", "ms", "% of total", "GFLOP", "TFLOP/s", "peak MiB", "peak above start MiB"], rows))
        rows = []
        for r in data["rows"]:
            tag = [r["sweep"], r["frames"], r["batch"], r["texts"],
                   f"{r.get('dtype', 'float16')}/{r.get('attention', 'sdpa')}"]
            if "error" in r:
                rows.append(tag + ["OOM"] + [None] * 11)
                continue
            g, s = r["gpu"], r["stage_ms"]
            pct = lambda k: 100 * g[k] if k in g else None  # noqa: E731
            rows.append(tag + [r["model_latency_ms_p50"], r["model_latency_ms_p95"], s["x_encoder"], s["predictor"],
                               s["y_encoder"], r["clips_per_s"], r.get("peak_allocated_mib"), g.get("power_w"),
                               r.get("joules_per_clip"), pct("sm_active"), pct("tensor_active"), pct("dram_active")])
        parts.append("## Sweeps (latency excludes video decoding)\n\n" + table(
            ["sweep", "frames", "batch", "texts", "dtype/attention", "p50 ms", "p95 ms", "x_enc ms", "pred ms", "y_enc ms",
             "clips/s", "peak MiB", "W", "J/clip", "SM %", "tensor %", "DRAM %"], rows))

    def csv_part(title, name, columns, limit=None):
        rows = read_csv(args.out / name)
        if rows:
            parts.append(f"## {title}\n\n" + table(columns, [[short(r[c]) for c in columns] for r in rows[:limit]]))

    csv_part("GPU busy time inside each stage", "gpu_idle.csv",
             ["stage", "gpu_ops_per_step", "span_us", "busy_us", "gpu_busy_pct"])
    csv_part("Kernel time by block", "kernels_by_block.csv", ["stage", "block", "calls_per_step", "us_per_step", "share_pct"])
    csv_part("Top 25 kernels", "kernels.csv",
             ["stage", "name", "calls_per_step", "us_per_step", "mean_us", "share_pct"], 25)
    counters = ncu_section(args.out / "ncu_raw.csv")
    if counters:
        parts.append("## Hardware counters, one block per model (Nsight Compute)\n\n" + counters)
    text = "\n\n".join(parts) + "\n"
    (args.out / "report.md").write_text(text)
    print(text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["sweep", "trace", "loop", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", default="configs/cluster.yaml")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--video", default="examples/sample.mp4")
    p.add_argument("--frames", type=int, default=8, help="trace: frames per clip")
    p.add_argument("--batch", type=int, default=1, help="trace: clips per batch")
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--seconds", type=float, default=6.0, help="sweep: length of each free-running measurement")
    p.add_argument("--region", choices=["step", "layer"], default="step", help="loop: what to capture")
    p.add_argument("--quick", action="store_true", help="sweep: baseline shape only")
    p.add_argument("--architecture-validation", action="store_true", help="random weights; timing only")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(format="%(message)s", stream=sys.stderr, level=logging.WARNING)
    {"sweep": cmd_sweep, "trace": cmd_trace, "loop": cmd_loop, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
