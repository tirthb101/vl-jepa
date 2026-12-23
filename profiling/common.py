"""Shared by the profiling scripts: the annotated workload, GPU sampling, timing, and helpers for traces and tables.

The text encoder always runs here: candidate embeddings are never read from outputs/cache.
"""

from __future__ import annotations

import bisect
import csv
import gc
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the project root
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


# --- timing ------------------------------------------------------------------------------------------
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


# --- kernels in a PyTorch trace ----------------------------------------------------------------------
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


# --- output ------------------------------------------------------------------------------------------
def write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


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
