"""The measurements of the two bench jobs. Run through slurm/versions.sbatch and slurm/scale.sbatch, from the project root.

    check      --out DIR                                do the GPU readings work? stops the job if not
    start      --out DIR --version V --cache empty|filled   load one version and time its first clip
    anchor     --out DIR --label NAME                   the original again, to see whether the timing drifts
    speed      --out DIR                                every version at four input sizes, several rounds
    scores     --out DIR                                do precision and compiling change the label ranking?
    grid       --out DIR                                clip length, batch size and precision, up to the memory limit
    grid       --out DIR --rounds 3                     the smaller fp16 sizes again, until each has 3 runs
    precision  --out DIR                                the fastest version in bf16 and fp32, the original with eager attention
    texts      --out DIR                                both with up to 4096 candidate texts
    sustained  --out DIR                                the fastest version without a break, minute by minute
    report     --out DIR                                collect everything in DIR into bench.md and CSV files

"The fastest version" encodes the candidate texts on every pass, like the original. A second one that caches them is timed
too, to show what caching saves.

Each measurement times the model with nothing else running, then repeats the loop while DCGM and nvidia-smi record.
Results are saved after every measurement. Run again with the same DIR, and what is already there is skipped.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import os
import random
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from common import (DCGM_FIELDS, MIB, STAGES, Annotator, Workload, dcgm_gpu_id, environment, percentile, table,
                    write_csv)  # also puts the project root on sys.path
from study import VARIANTS, as_first_measured, release
from vljepa.utils.preprocessing import find_videos, read_video, stream_video

ORIGINAL, FASTEST, CACHED = "original", "fastest, texts encoded", "fastest, texts cached"
OLD_NAMES = {"fastest": CACHED}  # in results of the first version of this script
VERSIONS = {  # name here: name in study.py
    ORIGINAL: "as shipped",
    "tables": "position tables once",
    "texts": "cached texts",
    "compile": "torch.compile",
    "compile+graphs": "torch.compile + CUDA graphs",
    "tables+compile": "position tables once + torch.compile",
    "tables+texts": "position tables once + cached texts",
    "tables+texts+compile": "all three, without CUDA graphs",
    FASTEST: "position tables once + torch.compile + CUDA graphs",
    CACHED: "all three, with CUDA graphs",
}
SIZES = [(8, 1), (8, 8), (32, 1), (64, 1)]  # frames, batch
GRID_FRAMES = (2, 4, 8, 16, 32, 64)  # the vision encoder was trained with up to 64 frames per clip
GRID_FIRST, GRID_MOST = 128, 4096  # frames in one batch, over all its clips: measured first, and the most tried
PRECISION_SIZES = [(8, 1), (8, 8), (8, 64), (64, 1), (64, 8)]
TEXT_COUNTS = (1, 4, 16, 64, 256, 1024, 4096)
SUSTAINED_SIZE, OOM = (8, 16), "out of memory"
P99_PASSES = 1000  # fewer passes than this say too little about the slowest 1%
LABELS = ["playing guitar", "playing basketball", "cooking", "a train arriving", "a person singing", "a street musician",
          "chopping vegetables", "frying food in a pan", "people waiting on a platform", "a crowd watching a game",
          "a man talking to the camera", "a woman walking a dog", "driving a car", "riding a bicycle", "swimming",
          "a football match", "dancing", "playing the piano", "a cat sleeping", "a news report", "a cartoon",
          "playing a video game", "boats on a river", "an airplane taking off"]
SCORED = [("fp32", "float32", ORIGINAL), ("fp16", "float16", ORIGINAL), ("bf16", "bfloat16", ORIGINAL),
          ("fp16, compile", "float16", "compile"), ("fp16, fastest", "float16", FASTEST),
          ("bf16, compile", "bfloat16", "compile"), ("bf16, fastest", "bfloat16", FASTEST)]


# --- GPU readings ------------------------------------------------------------------------------------
POWER_LIMIT, HEAT = 0x4, 0x20 | 0x40  # bits of the reasons for a lower clock (NVML clocks event reasons)
DEVICE_FIELDS = {"155": "power_w", "100": "sm_clock_mhz", "112": "clock_reasons", "156": "energy_mj"}
SMI_FIELDS = ["power.draw.instant", "clocks.sm", "temperature.gpu", "clocks_event_reasons.active"]


class Stream:
    """A program that prints one reading per line. Keeps every line with the time it arrived."""

    def __init__(self, command: list[str]):
        if shutil.which("stdbuf"):  # otherwise a program may hold its lines back when it writes to a pipe
            command = ["stdbuf", "-oL", *command]
        self.lines: list[tuple[float, str]] = []
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self) -> None:
        for line in self.process.stdout:
            self.lines.append((time.perf_counter(), line))

    def stop(self) -> list[tuple[float, str]]:
        for stop in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):  # dcgmi ends its watches properly on Ctrl-C
            self.process.send_signal(stop)
            try:
                self.process.wait(timeout=5)
                break
            except subprocess.TimeoutExpired:
                pass
        self.thread.join(timeout=10)
        return list(self.lines)


def parse_dcgm(lines: list[tuple[float, str]], names: list[str]) -> dict[str, list[tuple[float, float]]]:
    """(time, value) pairs per field. The first sample covers time before the measurement, so it is dropped."""
    out: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for t, line in lines:
        parts = line.split()
        if len(parts) == 2 + len(names) and parts[0] == "GPU":
            for name, value in zip(names, parts[2:]):
                try:
                    out[name].append((t, float(value)))
                except ValueError:
                    pass  # N/A
    return {k: v[1:] for k, v in out.items() if len(v) > 2}


def average_power(energy: list[tuple[float, float]], step: float) -> float | None:
    """Watts from the first and last value of the GPU's energy counter, in mJ."""
    if len(energy) < 5:
        return None
    seconds = energy[-1][0] - energy[0][0]
    expected = (len(energy) - 1) * step
    if seconds < expected / 2:  # the lines came all at once, so their arrival times mean nothing
        seconds = expected
    joules = (energy[-1][1] - energy[0][1]) / 1e3
    return joules / seconds if joules > 0 else None


class Recorder:
    STEP = 0.2  # seconds between readings

    def __init__(self, uuid: str | None):
        self.uuid = uuid
        self.dcgm = dcgm_gpu_id(uuid) if uuid else None
        self.streams: dict[str, Stream] = {}

    def start(self) -> None:
        self.streams = {}
        if not self.uuid:
            return
        ms = str(int(self.STEP * 1000))
        try:
            self.streams["smi"] = Stream(["nvidia-smi", "-i", self.uuid, "--format=csv,noheader,nounits",
                                          f"--query-gpu={','.join(SMI_FIELDS)}", "-lms", ms])
            if self.dcgm is not None:
                # Two programs, so that a device field this DCGM cannot print does not cost the utilisation.
                for name, fields in (("use", DCGM_FIELDS), ("device", DEVICE_FIELDS)):
                    self.streams[name] = Stream(["dcgmi", "dmon", "-i", self.dcgm, "-e", ",".join(fields), "-d", ms])
        except OSError as e:
            print(f"GPU readings: {e}", flush=True)

    def stop(self) -> dict:
        lines = {name: stream.stop() for name, stream in self.streams.items()}
        self.streams = {}
        out: dict = {}
        use = parse_dcgm(lines.get("use", []), list(DCGM_FIELDS.values()))
        out |= {k: statistics.fmean(x for _, x in v) for k, v in use.items()}
        device = parse_dcgm(lines.get("device", []), list(DEVICE_FIELDS.values()))
        if (watts := average_power(device.get("energy_mj", []), self.STEP)) is not None:
            out["energy_counter_w"] = watts
        smi = []
        for _, line in lines.get("smi", []):
            try:
                power, clock, heat, reasons = [x.strip() for x in line.split(",")]
                smi.append((float(power), float(clock), float(heat), int(reasons, 16)))
            except ValueError:
                pass  # an error message, or a value this GPU does not have
        reasons = [r[3] for r in smi[1:]]
        if len(smi) > 2:
            out |= {name: statistics.fmean(r[i] for r in smi[1:])
                    for i, name in enumerate(("power_w", "sm_clock_mhz", "temperature_c"))}
        else:
            out |= {k: statistics.fmean(x for _, x in device[k]) for k in ("power_w", "sm_clock_mhz") if k in device}
            reasons = [int(x) for _, x in device.get("clock_reasons", [])]
        if reasons:
            out["power_limited"] = statistics.fmean(bool(r & POWER_LIMIT) for r in reasons)
            out["heat_limited"] = statistics.fmean(bool(r & HEAT) for r in reasons)
        out["samples"] = {"dcgm": max(map(len, use.values()), default=0), "nvidia_smi": len(smi)}
        return out


# --- saving ------------------------------------------------------------------------------------------
class Results:
    """Rows in DIR/<name>.json. Each knows its GPU and job, because a job that is continued can get another GPU."""

    def __init__(self, args, name: str):
        self.path = args.out / f"{name}.json"
        self.uuid = gpu_uuid(args)
        self.where = {"gpu_uuid": self.uuid, "job": os.environ.get("SLURM_JOB_ID"), "host": os.uname().nodename}
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {"environment": environment(args), "rows": []}
        self.data["rows"] = renamed(self.data["rows"])

    def has(self, label: dict) -> bool:
        """Failed measurements are tried again. So is the original on a new GPU: the speedups there need it."""
        return any(r.get("error") in (None, OOM) and all(r.get(k) == v for k, v in label.items())
                   and (label.get("version") != ORIGINAL or r["gpu_uuid"] == self.uuid) for r in self.data["rows"])

    def add(self, label: dict, row: dict) -> None:
        self.data["rows"] = [r for r in self.data["rows"]
                             if not ("error" in r and all(r.get(k) == v for k, v in label.items()))]
        # Load: programs busy on the node's CPUs. A neighbour can slow the original, which is limited by the CPU.
        self.data["rows"].append(label | self.where | {"node_load": os.getloadavg()[0]} | row)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.data))
        temporary.replace(self.path)  # a job killed here keeps the old file


def renamed(rows: list[dict]) -> list[dict]:
    return [r | {"version": OLD_NAMES.get(r["version"], r["version"])} for r in rows]


def gpu_uuid(args) -> str | None:
    if args.device != "cuda":
        return None
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    return uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"


def attempt(results: Results, label: dict, fn) -> bool:
    try:
        row = fn()
        print(f"{time.strftime('%T')} {label}  p50 {row['ms_p50']:.2f} ms  {row['clips_per_s']:.1f} clips/s", flush=True)
    except Exception as e:  # noqa: BLE001 - one failure must not cost the rest of the job
        row = {"error": OOM if isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower() else f"{type(e).__name__}: {str(e)[:300]}"}
        print(f"{time.strftime('%T')} {label}  FAILED: {row['error']}", flush=True)
    results.add(label, row)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row.get("error") in (None, OOM)


# --- measuring ---------------------------------------------------------------------------------------
def build(args, version: str, frames: int = 8, batch: int = 1, texts: int = 4,
          dtype: str | None = None, attention: str | None = None) -> Workload:
    work = as_first_measured(Workload(args, frames=frames, batch=batch, texts=texts, dtype=dtype, attention=attention))
    for change in VARIANTS[VERSIONS[version]]:
        change(work)
    return work


def loop(work: Workload, seconds: float) -> tuple[list[float], float]:
    plain, times = Annotator(work.cuda), []
    work.sync()
    begin = time.perf_counter()
    while time.perf_counter() - begin < seconds or len(times) < 5:
        start = time.perf_counter()
        work.step(plain, decode=False)  # ends with a copy to the CPU, which waits for the GPU
        times.append((time.perf_counter() - start) * 1e3)
    return times, time.perf_counter() - begin


def first_clip(work: Workload) -> float:
    """Seconds for the first pass, which includes compiling. The video is decoded beforehand."""
    work.pixels = work.pipe.transform(read_frames(work))[None].expand(work.batch, -1, -1, -1, -1).contiguous()
    work.sync()
    start = time.perf_counter()
    work.step(Annotator(work.cuda), decode=False)
    return time.perf_counter() - start


def read_frames(work: Workload) -> np.ndarray:
    return read_video(work.args.video, work.frames)


def measure(work: Workload, recorder: Recorder | None, seconds: float) -> dict:
    row: dict = {"first_step_s": first_clip(work)}
    for _ in range(4):  # allocator, recording of CUDA graphs
        work.step(Annotator(work.cuda), decode=False)
    if work.cuda:
        torch.cuda.reset_peak_memory_stats()
    times, elapsed = loop(work, seconds)
    row |= {"ms_p50": percentile(times, 0.5), "clips_per_s": len(times) * work.batch / elapsed,
            "samples_ms": [round(t, 3) for t in times]}
    if work.cuda:
        free, total = torch.cuda.mem_get_info()
        row |= {"peak_mib": torch.cuda.max_memory_allocated() / MIB, "card_mib": (total - free) / MIB}
    if recorder is None:
        return row
    recorder.start()
    try:
        times, elapsed = loop(work, seconds)
    finally:
        gpu = recorder.stop()
    rate = len(times) * work.batch / elapsed
    row |= {"gpu": gpu, "recorded_ms_p50": percentile(times, 0.5), "recorded_clips_per_s": rate}
    for name, watts in (("joules_per_clip", "energy_counter_w"), ("sampled_joules_per_clip", "power_w")):
        if watts in gpu:
            row[name] = gpu[watts] / rate
    staged = Annotator(work.cuda, sync=True)  # last: waiting at every stage changes how the GPU is used
    for _ in range(max(3, min(10, int(5000 / row["ms_p50"])))):
        work.step(staged, decode=False)
    row["stage_ms"] = {s: statistics.median(staged.times[s]) for s in STAGES if staged.times[s]}
    return row


# --- the parts of the job ----------------------------------------------------------------------------
def cmd_check(args) -> None:
    recorder = Recorder(gpu_uuid(args))
    work = build(args, ORIGINAL)
    loop(work, 1)
    recorder.start()
    loop(work, 5)
    gpu = recorder.stop()
    release(work)
    (args.out / "check.json").write_text(json.dumps({"environment": environment(args), "gpu_uuid": recorder.uuid, "gpu": gpu}, indent=1))
    print("GPU readings:", json.dumps(gpu), flush=True)
    missing = [k for k in ("sm_active", "tensor_active", "dram_active", "power_w", "sm_clock_mhz", "power_limited") if k not in gpu]
    if "energy_counter_w" not in gpu:
        print("Note: no energy counter through DCGM. Energy will come from sampled power only.", flush=True)
    if missing:
        text = f"No readings for: {', '.join(missing)}. DCGM id of this GPU: {recorder.dcgm}."
        if not args.allow_missing:
            raise SystemExit(f"{text}\nStopping before the long measurements. Try another node, or submit with "
                             "ALLOW_MISSING=1 to go on without them.")
        print(text + " Going on, as asked.", flush=True)


def cmd_start(args) -> None:
    results = Results(args, "start")
    label = {"version": args.version, "cache": args.cache}
    if results.has(label):
        return
    begin = time.perf_counter()

    def run():
        work = build(args, args.version)
        loaded = time.perf_counter() - begin
        first = first_clip(work)
        times, elapsed = loop(work, 1)
        release(work)
        return {"load_s": loaded, "first_clip_s": first, "ms_p50": percentile(times, 0.5), "clips_per_s": len(times) / elapsed}

    if not attempt(results, label, run):
        raise SystemExit(1)


def cmd_anchor(args) -> None:
    results = Results(args, "anchor")
    label = {"version": ORIGINAL, "when": args.label}
    if not results.has(label):
        work = build(args, ORIGINAL)
        attempt(results, label, lambda: measure(work, None, args.seconds))
        release(work)


def cmd_speed(args) -> None:
    results, recorder, order = Results(args, "speed"), Recorder(gpu_uuid(args)), random.Random(args.seed)
    sizes = SIZES[:1] if args.quick else SIZES
    failed = 0
    for repeat in range(args.rounds):
        cases = [(v, *s) for v in VERSIONS for s in sizes]
        for version, frames, batch in order.sample(cases, len(cases)):
            label = {"version": version, "frames": frames, "batch": batch, "round": repeat}
            if results.has(label):
                continue
            work = None

            def run():
                nonlocal work
                work = build(args, version, frames, batch)  # fresh, so that no compiled code carries over
                return measure(work, recorder, args.seconds)

            failed += not attempt(results, label, run)
            release(work)
    if failed:
        raise SystemExit(f"{failed} measurements failed")


def cmd_grid(args) -> None:
    results, recorder = Results(args, "grid"), Recorder(gpu_uuid(args))
    shapes = [(f, 2**i) for f in GRID_FRAMES for i in range(12) if f * 2**i <= GRID_MOST]
    small, large = [s for s in shapes if s[0] * s[1] <= GRID_FIRST], [s for s in shapes if s[0] * s[1] > GRID_FIRST]
    if args.quick:
        small, large = small[:2], []
    half, passes = "float16", []  # version, precision, round, sizes; what matters most comes first
    for part in (small, large):
        passes += [(ORIGINAL, half, 0, part), (FASTEST, half, 0, part)]
    passes += [(ORIGINAL, dtype, 0, small + large) for dtype in ("bfloat16", "float32")]
    if args.rounds > 1:
        passes = [(version, half, i, small) for i in range(1, args.rounds) for version in (ORIGINAL, FASTEST)]
    failed = 0
    for version, dtype, repeat, shapes in passes:
        work = None

        def run():
            nonlocal work
            if version == ORIGINAL and work is not None:
                work.set_shape(frames, batch, 4)
            else:  # compiled code is made for one input size, so the fastest version starts afresh for each
                release(work)
                work = None
                work = build(args, version, frames, batch, dtype=dtype)
            return measure(work, recorder, args.seconds)

        for frames, batch in shapes:
            label = {"version": version, "dtype": dtype, "frames": frames, "batch": batch, "round": repeat}
            full = any(r.get("error") == OOM and (r["version"], r["dtype"], r["frames"]) == (version, dtype, frames)
                       and r["batch"] < batch for r in results.data["rows"])
            if not full and not results.has(label):
                failed += not attempt(results, label, run)
        release(work)
    if failed:
        raise SystemExit(f"{failed} measurements failed")


def one_by_one(args, name: str, settings: list[dict]) -> None:
    """Measurements that each load the model afresh."""
    results, recorder, failed = Results(args, name), Recorder(gpu_uuid(args)), 0
    for label in settings:
        if results.has(label):
            continue
        work = None

        def run():
            nonlocal work
            work = build(args, **label)
            return measure(work, recorder, args.seconds)

        failed += not attempt(results, label, run)
        release(work)
    if failed:
        raise SystemExit(f"{failed} measurements failed")


def cmd_precision(args) -> None:
    sizes = PRECISION_SIZES[:1] if args.quick else PRECISION_SIZES
    one_by_one(args, "precision", [{"version": FASTEST, "dtype": d, "frames": f, "batch": b}
                                   for d in ("float16", "bfloat16", "float32") for f, b in sizes]
               + [{"version": ORIGINAL, "dtype": "float16", "attention": a, "frames": 8, "batch": 1} for a in ("sdpa", "eager")])


def cmd_texts(args) -> None:
    counts = TEXT_COUNTS[:2] if args.quick else TEXT_COUNTS
    one_by_one(args, "texts", [{"version": v, "frames": 8, "batch": 1, "texts": n} for v in (ORIGINAL, FASTEST) for n in counts])


def cmd_sustained(args) -> None:
    """Back to back for several minutes: does the model slow down once the GPU is hot?"""
    results, recorder = Results(args, "sustained"), Recorder(gpu_uuid(args))
    frames, batch = SUSTAINED_SIZE
    label, work = {"version": FASTEST, "frames": frames, "batch": batch}, None
    if results.has(label):
        return

    def run():
        nonlocal work
        work = build(args, FASTEST, frames, batch)
        first_clip(work)
        loop(work, 1)
        minutes, seconds = [], 3 if args.quick else 60
        for _ in range(3 if args.quick else args.minutes):
            recorder.start()
            times, elapsed = loop(work, seconds)
            minutes.append({"ms_p50": percentile(times, 0.5), "clips_per_s": len(times) * batch / elapsed, "gpu": recorder.stop()})
        return {"ms_p50": statistics.median(m["ms_p50"] for m in minutes),
                "clips_per_s": statistics.median(m["clips_per_s"] for m in minutes), "minutes": minutes}

    ok = attempt(results, label, run)
    release(work)
    if not ok:
        raise SystemExit(1)


def cut_windows(work: Workload, videos: list[str], limit: int) -> list[tuple[str, torch.Tensor]]:
    """Up to `limit` evenly spread windows per video, cut the way streaming does."""
    size, out = work.frames, []
    for video in find_videos(videos):
        frames = [work.pipe.transform(f[None])[0] for _, f in stream_video(video, work.pipe.cfg.streaming.sample_fps)]
        last = len(frames) - size
        for i in sorted(set(np.linspace(0, last, limit).astype(int).tolist())) if last >= 0 else []:
            out.append((f"{video.name}@{i}", torch.stack(frames[i : i + size])[None]))
    if not out:
        raise SystemExit("no video is long enough for the score check")
    return out


def changes(scores: torch.Tensor, reference: torch.Tensor) -> dict:
    order, expected = scores.argsort(1, descending=True), reference.argsort(1, descending=True)
    best, moved = reference.sort(1, descending=True).values, order[:, 0] != expected[:, 0]
    return {"best_label_changed": int(moved.sum()),
            "top5_changed": sum(set(a) != set(b) for a, b in zip(order[:, :5].tolist(), expected[:, :5].tolist())),
            "max_score_change": (scores - reference).abs().max().item(),
            # Where the best label changed: its largest lead over the second label before.
            "largest_lead_lost": (best[:, 0] - best[:, 1])[moved].max().item() if moved.any() else 0.0}


def cmd_scores(args) -> None:
    path = args.out / "scores.json"
    if path.exists() and not json.loads(path.read_text())["failed"]:
        return
    clips, scores, failed = None, {}, {}
    for name, dtype, version in (SCORED[0], SCORED[1], SCORED[4]) if args.quick else SCORED:
        work = None
        try:
            work = build(args, version, dtype=dtype)
            clips = clips or cut_windows(work, args.videos, 5 if args.quick else args.per_video)
            work.texts, rows = list(LABELS), []
            for _, pixels in [clips[0]] * 4 + clips:  # the first four compile and record the CUDA graphs
                work.pixels = pixels
                rows.append(work.step(Annotator(work.cuda), decode=False)[0].float().clone())
            scores[name] = torch.stack(rows[4:])
            print(f"scores: {name}, {len(clips)} windows", flush=True)
        except Exception as e:  # noqa: BLE001 - the other versions still run
            failed[name] = f"{type(e).__name__}: {str(e)[:300]}"
            print(f"scores: {name} FAILED: {failed[name]}", flush=True)
        release(work)
    path.write_text(json.dumps({
        "environment": environment(args), "failed": failed, "labels": LABELS, "clips": [c[0] for c in clips or []],
        "scores": {k: v.tolist() for k, v in scores.items()},
        "against": {ref: {k: changes(v, scores[ref]) for k, v in scores.items() if k != ref}
                    for ref in ("fp32", "fp16") if ref in scores}}))
    if failed:
        raise SystemExit(f"{len(failed)} versions failed")


# --- report ------------------------------------------------------------------------------------------
def load(out: Path, name: str) -> list[dict]:
    path = out / f"{name}.json"
    return renamed(json.loads(path.read_text())["rows"]) if path.exists() else []


def middle(rows: list[dict], *path: str) -> float | None:
    values = []
    for value in rows:
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        if value is not None:
            values.append(value)
    return statistics.median(values) if values else None


def speedup(rows: list[dict], everything: list[dict]) -> float | None:
    """Against the original at the same size and precision on the same GPU."""
    ratios = []
    for r in rows:
        base = middle([o for o in everything if o["version"] == ORIGINAL and o["gpu_uuid"] == r["gpu_uuid"]
                       and all(o.get(k) == r.get(k) for k in ("frames", "batch", "dtype"))], "ms_p50")
        if base:
            ratios.append(base / r["ms_p50"])
    return statistics.median(ratios) if ratios else None


def summarize(rows: list[dict], everything: list[dict]) -> dict:
    def percent(*path):
        value = middle(rows, *path)
        return None if value is None else 100 * value

    p50, passes = [r["ms_p50"] for r in rows], [t for r in rows for t in r["samples_ms"]]
    recorded, clean = middle(rows, "recorded_ms_p50"), statistics.median(p50)
    return {"runs": len(rows), "p50 ms": clean, "lowest": min(p50), "highest": max(p50),
            "p95 ms": percentile(passes, 0.95), "p99 ms": percentile(passes, 0.99) if len(passes) >= P99_PASSES else None,
            "passes": len(passes), "clips/s": middle(rows, "clips_per_s"), "speedup": speedup(rows, everything),
            **{f"{s} ms": middle(rows, "stage_ms", s) for s in ("x_encoder", "predictor", "y_encoder")},
            "peak MiB": middle(rows, "peak_mib"), "card MiB": middle(rows, "card_mib"),
            "SM active %": percent("gpu", "sm_active"), "SM occupancy %": percent("gpu", "sm_occupancy"),
            "tensor active %": percent("gpu", "tensor_active"), "DRAM active %": percent("gpu", "dram_active"),
            "W": middle(rows, "gpu", "power_w"), "MHz": middle(rows, "gpu", "sm_clock_mhz"),
            "C": middle(rows, "gpu", "temperature_c"), "power limited %": percent("gpu", "power_limited"),
            "heat limited %": percent("gpu", "heat_limited"), "J/clip": middle(rows, "joules_per_clip"),
            "J/clip sampled": middle(rows, "sampled_joules_per_clip"),
            "readings cost %": 100 * (recorded / clean - 1) if recorded else None}


def pick(rows: list[dict], columns: list[str]) -> str:
    return table(columns, [[r[c] for c in columns] for r in rows])


def cmd_report(args) -> None:
    everything = {n: load(args.out, n) for n in ("start", "speed", "grid", "precision", "texts", "sustained", "anchor")}
    good = {k: [r for r in v if "error" not in r] for k, v in everything.items()}
    parts = ["# Profiling bench", "Times are for the model only, per batch, and leave out video decoding.",
             f"'{FASTEST}' has the position tables computed once and torch.compile with CUDA graphs. Like the original, it runs "
             f"the Y-Encoder on every pass. '{CACHED}' also reuses the encoded candidate texts, so it skips the Y-Encoder: the "
             "difference between the two is what caching saves."]
    if (path := args.out / "check.json").exists():
        env = json.loads(path.read_text())["environment"]
        parts.append(f"{env.get('gpu', env['device'])} on {env['host']}, PyTorch {env['torch']}, CUDA {env.get('cuda')}. "
                     "Driver, power limit and code version are in setup.txt.")
    if len(gpus := {r["gpu_uuid"] for v in good.values() for r in v}) > 1:
        parts.append(f"**Warning: this job was continued on another GPU, {len(gpus)} in total.** Speedups still compare with "
                     "the original on the same GPU. Other numbers mix GPUs.")
    errors = [[k, ", ".join(f"{a}={r[a]}" for a in ("version", "dtype", "frames", "batch", "texts", "round", "cache") if a in r), r["error"]]
              for k, v in everything.items() for r in v if r.get("error") not in (None, OOM)]
    if errors:
        parts.append("## Failed measurements\n\n" + table(["part", "setting", "error"], errors))

    groups = defaultdict(list)
    for r in good["speed"]:
        groups[r["frames"], r["batch"], r["version"]].append(r)
    lines = [{"frames": f, "batch": b, "version": v} | summarize(groups[f, b, v], good["speed"])
             for f, b in SIZES for v in VERSIONS if (f, b, v) in groups]
    if lines:
        write_csv(args.out / "speed.csv", lines)
        key = ["frames", "batch", "version"]
        parts.append("## Speed\n\nTimed with no other program reading the GPU. Median over the rounds. Percentiles are over the "
                     f"passes of all rounds; p99 needs at least {P99_PASSES}. Stage times come from separate passes that wait "
                     "for the GPU after each stage.\n\n" + pick(lines, key + [
                         "runs", "p50 ms", "lowest", "highest", "p95 ms", "p99 ms", "clips/s", "speedup", "x_encoder ms",
                         "predictor ms", "y_encoder ms", "peak MiB", "card MiB"]))
        parts.append("## Hardware use\n\nFrom a second loop right after the timed one. Power limited: share of readings in which "
                     "the power limit held the clock down. J/clip uses the GPU's energy counter, J/clip sampled the power "
                     "readings. Readings cost: how much slower the model ran while being recorded.\n\n" + pick(lines, key + [
                         "SM active %", "tensor active %", "DRAM active %", "W", "MHz", "C", "power limited %",
                         "heat limited %", "J/clip", "J/clip sampled", "readings cost %"]))
    if good["grid"]:
        groups = defaultdict(list)
        for r in good["grid"]:
            groups[r["version"], r["dtype"], r["frames"], r["batch"]].append(r)
        order = ["float16", "bfloat16", "float32"]
        lines = [{"version": v, "dtype": d, "frames": f, "batch": b, "total frames": f * b} | summarize(rows, good["grid"])
                 for (v, d, f, b), rows in groups.items()]
        lines.sort(key=lambda r: (list(VERSIONS).index(r["version"]), order.index(r["dtype"]), r["frames"], r["batch"]))
        write_csv(args.out / "grid.csv", lines)
        parts.append("## Clip length and batch size\n\nMedian over the runs, up to the memory limit.\n\n" + pick(lines, [
            "version", "dtype", "frames", "batch", "total frames", "runs", "p50 ms", "lowest", "highest", "clips/s", "speedup", "SM active %", "tensor active %",
            "DRAM active %", "W", "MHz", "power limited %", "J/clip", "peak MiB"]))
        best = {}
        for r in lines:
            if (k := (r["version"], r["dtype"], r["frames"])) not in best or r["clips/s"] > best[k]["clips/s"]:
                best[k] = r
        parts.append("Batch size with the most clips per second:\n\n" + pick(
            list(best.values()), ["version", "dtype", "frames", "batch", "clips/s", "p50 ms", "power limited %", "MHz"]))
        full = [[r["version"], r["dtype"], r["frames"], r["batch"]] for r in everything["grid"] if r.get("error") == OOM]
        if full:
            parts.append("Did not fit in GPU memory:\n\n" + table(["version", "dtype", "frames", "batch"], full))
    for name, title, keys in (("precision", "Precision and attention", ["version", "dtype", "attention"]),
                              ("texts", "Number of candidate texts", ["version", "texts"])):
        if everything[name]:
            lines = [{k: r.get(k, "sdpa") for k in keys} | {"frames": r["frames"], "batch": r["batch"]} | summarize([r], []) for r in good[name]]
            text = pick(lines, [*keys, "frames", "batch", "p50 ms", "clips/s", "x_encoder ms", "predictor ms", "y_encoder ms",
                                "SM active %", "W", "MHz", "power limited %", "J/clip", "peak MiB"])
            write_csv(args.out / f"{name}.csv", lines)
            full = [f"{r['version']}, {r[keys[-1] if name == 'texts' else 'dtype']} at {r['frames']} / {r['batch']}" for r in everything[name] if r.get("error") == OOM]
            parts.append(f"## {title}\n\nOne run each.\n\n" + text + (f"\n\nOut of memory: {', '.join(full)}." if full else ""))
    for r in good["sustained"]:
        rows = [[i, m["ms_p50"], m["clips_per_s"], *(m["gpu"].get(k) for k in ("temperature_c", "power_w", "sm_clock_mhz")),
                 100 * m["gpu"]["power_limited"] if "power_limited" in m["gpu"] else None] for i, m in enumerate(r["minutes"], 1)]
        parts.append(f"## Without a break\n\nThe version '{r['version']}' at {r['frames']} frames, batch {r['batch']}, while being "
                     "recorded.\n\n" + table(["minute", "p50 ms", "clips/s", "C", "W", "MHz", "power limited %"], rows))
    if good["start"]:
        rows = sorted(good["start"], key=lambda r: (list(VERSIONS).index(r["version"]), r["cache"]))
        parts.append("## First clip\n\nIn a new program each time, 8 frames, batch 1. Empty and filled refer to the cache of "
                     "torch.compile on disk.\n\n" + table(["version", "compile cache", "load s", "first clip s"],
                     [[r["version"], r["cache"], r["load_s"], r["first_clip_s"]] for r in rows]))
    if good["anchor"]:
        parts.append("## Drift\n\nThe original at 8 frames, batch 1, during the job. It links the two bench "
                     "jobs, and shows if a neighbour on the node disturbed the timing. Node load: programs busy on its CPUs.\n\n" + table(
            ["when", "p50 ms", "node load"], [[r["when"], r["ms_p50"], r["node_load"]] for r in good["anchor"]]))
    if (path := args.out / "scores.json").exists():
        data = json.loads(path.read_text())
        text = [f"## Label ranking\n\n{len(data['clips'])} windows of real video, {len(data['labels'])} labels. This shows whether "
                "answers change, not whether they are right. The sample video has only four scenes, so many windows look alike: "
                "this is thin evidence for other videos. Lead lost: where the best label changed, its largest lead before."]
        for reference, rows in data["against"].items():
            text.append(f"Against {reference}, not compiled:\n\n" + table(
                ["version", "best label changed", "top 5 changed", "max score change", "largest lead lost"],
                [[k, r["best_label_changed"], r["top5_changed"], f"{r['max_score_change']:.1e}",
                  f"{r['largest_lead_lost']:.1e}"] for k, r in rows.items()]))
        text += [f"{name} failed: {error}" for name, error in data["failed"].items()]
        parts.append("\n\n".join(text))
    lines = []
    for path in args.out.glob("nsight/*/whole.csv"):
        with path.open(newline="") as f:
            lines += csv.DictReader(f)
    if lines:
        runs = ["original", "compiled", "encoded-graphs", "encoded-kernels", "fast-graphs", "fast-kernels"]
        lines.sort(key=lambda r: (int(r["frames"]), int(r["batch"]), runs.index(r["trace"])))
        write_csv(args.out / "traces.csv", lines)
        kinds = [k for k in lines[0] if k.endswith(": ms")]
        parts.append("## Nsight traces by input size\n\nPer pass. Take speed from the column without Nsight, which slows every launch. "
                     f"compiled has no CUDA graphs. The two encoded traces are of '{FASTEST}'. encoded-graphs shows each CUDA "
                     "graph as one block: use it for busy and idle time. encoded-kernels shows every kernel: "
                     "use it for counts and kernel times.\n\n" + table(
                         ["trace", "frames", "batch", "ms without Nsight", "launch calls", "kernels", "busy ms", "idle ms", "busy %"],
                         [[r[k] for k in ("trace", "frames", "batch", "ms_without_nsight", "launch calls", "kernels", "busy ms",
                                          "idle ms", "busy %")] for r in lines]))
        parts.append("Kernel time by type, in ms per pass:\n\n" + table(
            ["trace", "frames", "batch", *(k.removesuffix(": ms") for k in kinds)],
            [[r["trace"], r["frames"], r["batch"], *(r[k] for k in kinds)] for r in lines if not r["trace"].endswith("-graphs")]))
    parts.append("## More detail\n\n- nsight/SIZE/nsight.md: stages, layers and longest kernels at that input size\n"
                 "- kernels/SIZE/report.md: kernel time by layer, not compiled, with the position tables computed once\n- weights/report.md: weights and operation counts")
    text = "\n\n".join(parts) + "\n"
    (args.out / "bench.md").write_text(text)
    print(text)


def main() -> None:
    commands = {"check": cmd_check, "start": cmd_start, "anchor": cmd_anchor, "speed": cmd_speed, "scores": cmd_scores,
                "grid": cmd_grid, "precision": cmd_precision, "texts": cmd_texts, "sustained": cmd_sustained, "report": cmd_report}
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=list(commands))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", default="configs/cluster.yaml")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--video", default="examples/sample.mp4")
    p.add_argument("--videos", nargs="+", default=["examples"], help="scores: files or folders to cut windows from")
    p.add_argument("--per-video", type=int, default=50, help="scores: most windows from one video")
    p.add_argument("--seconds", type=float, default=20.0, help="length of each of the two loops")
    p.add_argument("--rounds", type=int, default=None, help="speed: times to go through every setting; grid: see above")
    p.add_argument("--seed", type=int, default=1, help="speed: order of the settings")
    p.add_argument("--version", choices=list(VERSIONS), default=ORIGINAL, help="start: which version")
    p.add_argument("--cache", choices=["empty", "filled"], default="empty", help="start: state of the compile cache")
    p.add_argument("--label", default="now", help="anchor: name of this moment")
    p.add_argument("--minutes", type=int, default=10, help="sustained: how long")
    p.add_argument("--allow-missing", action="store_true", help="check: go on without DCGM or power readings")
    p.add_argument("--quick", action="store_true", help="a few settings, to test the script")
    p.add_argument("--architecture-validation", action="store_true", help="random weights; timing only")
    args = p.parse_args()
    if args.rounds is None:
        args.rounds = 3 if args.command == "speed" else 1
    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(format="%(message)s", stream=sys.stderr, level=logging.WARNING)
    commands[args.command](args)


if __name__ == "__main__":
    main()
