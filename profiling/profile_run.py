"""Profile the inference pipeline on one GPU. Run through profile.sbatch, from the project root.

    python profiling/profile_run.py sweep  --out DIR   time, memory, power per stage; frame/batch/dtype sweeps
    python profiling/profile_run.py trace  --out DIR   PyTorch profiler: every kernel, by stage and layer
    python profiling/profile_run.py loop   --out DIR   plain NVTX-annotated iterations, to run under nsys or ncu
    python profiling/profile_run.py report --out DIR   collect everything in DIR into report.md

The text encoder always runs here: candidate embeddings are never read from outputs/cache.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import gc
import json
import logging
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, os.getcwd())  # the project root
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

from vljepa.models.projections import normalize
from vljepa.pipeline.inference import InferencePipeline
from vljepa.utils.config import load_config
from vljepa.utils.preprocessing import read_video

TEXTS = ["playing guitar", "playing basketball", "cooking", "a train arriving"]
STAGES = ["decode_video", "preprocess", "copy_to_gpu", "x_encoder", "query_embed", "predictor", "y_encoder", "rank"]
GPU_STAGES = ["copy_to_gpu", "x_encoder", "predictor", "y_encoder", "rank"]
NEURAL = ["vision_encoder", "query_encoder", "predictor", "text_encoder"]
GIB, MIB = 2**30, 2**20


# --- annotated pipeline ------------------------------------------------------------------------------
class Annotator:
    """Names regions for whichever profiler is attached and, if asked, times them.

    sync=True waits for the GPU at each stage boundary, so stage times are true costs. That hides any
    CPU/GPU overlap, so end-to-end latency is measured separately with sync=False.
    """

    def __init__(self, cuda: bool, nvtx: bool = False, record: bool = False, sync: bool = False):
        self.cuda, self.nvtx, self.record, self.sync = cuda, nvtx and cuda, record, sync
        self.times: dict[str, list[float]] = defaultdict(list)
        self.memory: dict[str, dict[str, float]] = {}
        self._open: list = []

    def push(self, name: str) -> None:
        if self.nvtx:
            torch.cuda.nvtx.range_push(name)
        if self.record:
            r = torch.profiler.record_function(name)
            r.__enter__()
            self._open.append(r)

    def pop(self) -> None:
        if self.record:
            self._open.pop().__exit__(None, None, None)
        if self.nvtx:
            torch.cuda.nvtx.range_pop()

    @contextmanager
    def stage(self, name: str):
        if self.sync and self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
        start = time.perf_counter()
        self.push(name)
        try:
            yield
        finally:
            self.pop()
            if self.sync:
                if self.cuda:
                    torch.cuda.synchronize()
                    self.memory[name] = {"before_mib": before / MIB,
                                         "peak_mib": torch.cuda.max_memory_allocated() / MIB}
                self.times[name].append((time.perf_counter() - start) * 1e3)

    def hook_layers(self, model) -> list:
        """Ranges such as x_encoder.layer.03 and x_encoder.attention around each transformer block."""
        handles = []

        def wrap(module, name):
            handles.append(module.register_forward_pre_hook(lambda m, a, n=name: self.push(n)))
            handles.append(module.register_forward_hook(lambda m, a, o: self.pop()))

        for stage, layers in transformer_layers(model).items():
            for i, layer in enumerate(layers):
                wrap(layer, f"{stage}.layer.{i:02d}")
                wrap(getattr(layer, "attention", None) or layer.self_attn, f"{stage}.attention")
                wrap(layer.mlp, f"{stage}.mlp")
        return handles


def transformer_layers(model) -> dict:
    return {"x_encoder": model.component("vision_encoder").encoder.layer,
            "predictor": model.component("predictor").layers,
            "y_encoder": model.component("text_encoder").backbone.layers}


class Workload:
    """The classify task, step by step, with the project's own components."""

    def __init__(self, args, frames: int = 8, batch: int = 1, texts: int = len(TEXTS),
                 dtype: str | None = None, attention: str | None = None):
        overrides = [f"hardware.device={args.device}", f"vision.num_frames={frames}"]
        if attention:
            overrides.append(f"hardware.attention={attention}")
        if dtype:
            overrides += [f"hardware.dtype.{c}={dtype}" for c in ("vision_encoder", "predictor")]
        if args.architecture_validation:
            overrides.append("run_mode=architecture")
        self.args = args
        self.pipe = InferencePipeline(load_config(args.config, overrides))
        self.model, self.device = self.pipe.model, self.pipe.devices.device
        self.cuda = self.device.type == "cuda"
        self.load_stats = self._load()
        self.query = self.pipe.query_or_default(None)
        self.set_shape(frames, batch, texts)

    def _load(self) -> dict:
        stats = {}
        for name in NEURAL:
            before = torch.cuda.memory_allocated() if self.cuda else 0
            start = time.perf_counter()
            module = self.model.component(name)
            loaded = time.perf_counter()
            module.to(self.pipe.devices.device_for(name))
            self.sync()
            params = list(module.parameters())
            stats[name] = {
                "device": str(params[0].device), "dtype": str(params[0].dtype).removeprefix("torch."),
                "params_m": sum(p.numel() for p in params) / 1e6,
                "weights_mib": sum(p.numel() * p.element_size() for p in params) / MIB,
                "gpu_allocated_mib": (torch.cuda.memory_allocated() - before) / MIB if self.cuda else 0,
                "read_s": loaded - start, "move_to_gpu_s": time.perf_counter() - loaded}
        return stats

    def set_shape(self, frames: int, batch: int, texts: int) -> None:
        self.frames, self.batch = frames, batch
        self.texts = [TEXTS[i % len(TEXTS)] for i in range(texts)]
        self.pixels = None

    def sync(self) -> None:
        if self.cuda:
            torch.cuda.synchronize()

    @torch.inference_mode()
    def step(self, ann: Annotator, decode: bool = True) -> torch.Tensor:
        """One classify call. decode=False reuses the first call's pixels, to isolate the model."""
        if decode or self.pixels is None:
            with ann.stage("decode_video"):
                raw = read_video(self.args.video, self.frames)
            with ann.stage("preprocess"):
                self.pixels = self.pipe.transform(raw)[None].expand(self.batch, -1, -1, -1, -1).contiguous()
        with ann.stage("copy_to_gpu"):
            pixels = self.pixels.to(self.device)
        with ann.stage("x_encoder"):
            tokens = self.model.component("vision_encoder")(pixels)
        with ann.stage("query_embed"):
            embeds, mask = self.model.component("query_encoder")([self.query] * self.batch)
        with ann.stage("predictor"):
            predicted = self.model.component("predictor")(tokens, embeds.to(self.device), mask.to(self.device))
        with ann.stage("y_encoder"):
            targets = self.model.component("text_encoder")(self.texts)
        with ann.stage("rank"):
            return (normalize(predicted) @ normalize(targets).T).cpu()

    def close(self) -> None:
        for name in NEURAL:
            self.model.release(name)
        gc.collect()
        if self.cuda:
            torch.cuda.empty_cache()


# --- power and utilisation ---------------------------------------------------------------------------
def dcgm_gpu_id(uuid: str) -> str | None:
    """dcgmi talks to a node-wide daemon that sees every GPU, so find ours by UUID."""
    try:
        text = subprocess.run(["dcgmi", "discovery", "-l"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    current = None
    for line in text.splitlines():
        if m := re.match(r"\|\s*(\d+)\s*\|", line):
            current = m[1]
        if uuid in line:
            return current
    return None


DCGM_FIELDS = {"1002": "sm_active", "1003": "sm_occupancy", "1004": "tensor_active", "1005": "dram_active",
               "1007": "fp32_active", "1008": "fp16_active", "1009": "pcie_tx_bytes_s", "1010": "pcie_rx_bytes_s"}


def parse_dmon(text: str) -> dict[str, float]:
    columns: dict[str, list[float]] = defaultdict(list)
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 + len(DCGM_FIELDS) and parts[0] == "GPU":
            for name, value in zip(DCGM_FIELDS.values(), parts[2:]):
                try:
                    columns[name].append(float(value))
                except ValueError:
                    pass  # N/A
    # Without its first sample, which covers time before the measurement started.
    return {k: statistics.fmean(v[1:] or v) for k, v in columns.items()}


class GpuSampler:
    """Polls nvidia-smi for power, and DCGM for hardware utilisation, while a loop is running."""

    def __init__(self, cuda: bool):
        self.uuid = self.dcgm = None
        if cuda:
            uuid = str(torch.cuda.get_device_properties(0).uuid)
            self.uuid = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
            self.dcgm = dcgm_gpu_id(self.uuid)

    def _poll(self) -> None:
        query = ["nvidia-smi", "-i", self.uuid, "--format=csv,noheader,nounits",
                 "--query-gpu=power.draw.instant,clocks.sm,memory.used,temperature.gpu"]
        while not self._stop.is_set():
            try:
                out = subprocess.run(query, capture_output=True, text=True, timeout=10).stdout
                self.rows.append([float(x) for x in out.strip().split(",")])
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            self._stop.wait(0.1)

    def start(self, seconds: float) -> None:
        self.rows, self._stop, self._dmon = [], threading.Event(), None
        if self.uuid:
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        if self.dcgm is not None:
            count = max(3, int(seconds / 0.2) - 3)
            self._dmon = subprocess.Popen(["dcgmi", "dmon", "-i", self.dcgm, "-e", ",".join(DCGM_FIELDS),
                                           "-d", "200", "-c", str(count)],
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def stop(self) -> dict:
        if not self.uuid:
            return {}
        self._stop.set()
        self._thread.join()
        out = {}
        if self.rows:
            for i, name in enumerate(["power_w", "sm_clock_mhz", "gpu_memory_used_mib", "temperature_c"]):
                out[name] = statistics.fmean(r[i] for r in self.rows)
        if self._dmon:
            try:
                text = self._dmon.communicate(timeout=10)[0]
            except subprocess.TimeoutExpired:
                self._dmon.kill()
                text = self._dmon.communicate()[0]
            out |= parse_dmon(text)
        return out


# --- sweep -------------------------------------------------------------------------------------------
def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def measure(work: Workload, sampler: GpuSampler, iters: int, seconds: float) -> dict:
    """Stage costs and memory from synchronised steps, then latency and power from free-running ones."""
    plain = Annotator(work.cuda)
    for _ in range(3):  # allocator, kernel selection, lazy initialisation
        work.step(plain, decode=False)
    staged = Annotator(work.cuda, sync=True)
    for _ in range(iters):
        work.step(staged, decode=True)
    row = {"stage_ms": {s: statistics.median(staged.times[s]) for s in STAGES},
           "stage_memory": staged.memory}

    work.sync()
    if work.cuda:
        torch.cuda.reset_peak_memory_stats()
    latencies = []
    sampler.start(seconds)
    begin = time.perf_counter()
    while (elapsed := time.perf_counter() - begin) < seconds or len(latencies) < 5:
        start = time.perf_counter()
        work.step(plain, decode=False)  # ends with a copy to the CPU, which waits for the GPU
        latencies.append((time.perf_counter() - start) * 1e3)
    elapsed = time.perf_counter() - begin
    row["gpu"] = sampler.stop()
    row |= {"model_latency_ms_p50": percentile(latencies, 0.5), "model_latency_ms_p95": percentile(latencies, 0.95),
            "clips_per_s": len(latencies) * work.batch / elapsed,
            "latency_samples_ms": [round(x, 3) for x in latencies]}
    if row["gpu"].get("power_w"):
        row["joules_per_clip"] = row["gpu"]["power_w"] / row["clips_per_s"]
    if work.cuda:
        free, total = torch.cuda.mem_get_info()
        row |= {"peak_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
                "reserved_mib": torch.cuda.memory_reserved() / MIB, "device_used_mib": (total - free) / MIB}
    return row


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
def kernels_from_trace(events: list[dict]) -> list[dict]:
    """Attribute every GPU kernel and copy to the stage, layer and block whose code launched it.

    A kernel runs later than its launch, so match on the launch call (same correlation id) rather than
    on GPU timestamps.
    """
    launches = {e["args"]["correlation"]: e for e in events
                if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {})}
    ranges = sorted((e["ts"], e["ts"] + e["dur"], e["name"], e["tid"]) for e in events
                    if e.get("cat") == "user_annotation" and e["name"].split(".")[0] in STAGES)
    starts = [r[0] for r in ranges]
    rows = []
    for e in events:
        if e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        row = {"stage": "other", "layer": "", "block": "", "kind": e["cat"], "name": e["name"],
               "us": e["dur"], "ts": e["ts"], "bytes": e["args"].get("bytes", 0)}
        if launch := launches.get(e["args"].get("correlation")):
            t = launch["ts"]
            for begin, end, name, tid in ranges[: bisect.bisect_right(starts, t)]:
                if end < t or tid != launch["tid"]:
                    continue
                if name in STAGES:
                    row["stage"] = name
                elif ".layer." in name:
                    row["layer"] = name.rsplit(".", 1)[1]
                else:
                    row["block"] = name.split(".", 1)[1]
        rows.append(row)
    return rows


def busy_us(rows: list[dict]) -> float:
    """Union of the time intervals, so overlapping work isn't counted twice."""
    total, reach = 0.0, float("-inf")
    for r in sorted(rows, key=lambda r: r["ts"]):
        end = r["ts"] + r["us"]
        total += max(0.0, end - max(reach, r["ts"]))
        reach = max(reach, end)
    return total


def write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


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

    work = Workload(args)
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
def environment(args) -> dict:
    env = {"torch": torch.__version__, "device": args.device, "host": os.uname().nodename,
           "job": os.environ.get("SLURM_JOB_ID"), "video": args.video}
    if args.device == "cuda":
        p = torch.cuda.get_device_properties(0)
        env |= {"gpu": p.name, "gpu_memory_gib": round(p.total_memory / GIB, 1), "cuda": torch.version.cuda}
    return env


def table(headers: list[str], rows: list[list]) -> str:
    def cell(x):
        if x is None:
            return "-"
        return f"{x:.2f}" if isinstance(x, float) else str(x).replace("|", "/")
    lines = ["| " + " | ".join(headers) + " |", "|" + " --- |" * len(headers)]
    return "\n".join(lines + ["| " + " | ".join(map(cell, r)) + " |" for r in rows])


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
