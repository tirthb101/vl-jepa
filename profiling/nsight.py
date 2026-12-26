"""Nsight Systems traces of the original and the sped-up model. Run through nsight.sbatch, from the project root.

    python profiling/nsight.py loop   --run NAME --out DIR   repeat one version of the model, to run alone or under nsys
    python profiling/nsight.py check  --run NAME --out DIR   is the detailed trace complete?
    python profiling/nsight.py report --out DIR              compare the traces in DIR: nsight.md and CSV files

The original is the code as first measured. The sped-up version has the position tables computed once, the candidate
texts cached, and torch.compile with CUDA graphs. The bench jobs use a sped-up version that encodes the texts on every
pass, like the original. Video decoding is left out.

Each version is also recorded with --detailed, for looking at in Nsight: labels for single layers, video decoding, system
calls and memory use. That slows the program down, so all results come from the light traces and the runs without Nsight.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sqlite3
import statistics
import sys
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import torch

from common import GPU_STAGES, Annotator, Workload, busy_us, environment, table, transformer_layers, write_csv
from study import VARIANTS, as_first_measured

ORIGINAL, FAST = "as shipped", "all three, with CUDA graphs"
COMPILED, ENCODED = "position tables once + torch.compile", "position tables once + torch.compile + CUDA graphs"
RUNS = {  # name of the trace: version of the model, what it is for
    "original": (ORIGINAL, "Original"),
    # The next three only in the bench jobs
    "compiled": (COMPILED, "Sped-up, texts encoded, without CUDA graphs"),
    "encoded-graphs": (ENCODED, "Sped-up, texts encoded, each CUDA graph as one block"),
    "encoded-kernels": (ENCODED, "Sped-up, texts encoded, every kernel inside the graphs"),
    "fast-graphs": (FAST, "Sped-up, each CUDA graph as one block"),
    "fast-kernels": (FAST, "Sped-up, every kernel inside the graphs"),
}
WITH_KERNELS = ["encoded-kernels", "fast-kernels"]
KINDS = ["matrix multiply", "attention", "convolution", "fused by torch.compile", "other small kernels",
         "copies and fills", "whole CUDA graphs"]


# --- target for nsys ---------------------------------------------------------------------------------
def label_layers(work: Workload, ann: Annotator, version: str) -> None:
    """Name single layers in the trace without changing what runs. Call it after the warm-up, when all is compiled.

    Hooks would become part of the compiled code, so in the sped-up model the labels go around it. That reaches the
    predictor, whose layers are compiled one by one. The vision encoder is a single CUDA graph, which the CPU starts with
    one call, so there is no moment at which to label its layers. layers.csv has their times instead.
    """
    if version == ORIGINAL:
        ann.hook_layers(work.model)
        return

    def labelled(compiled, name):
        def call(*args, **kwargs):
            ann.push(name)
            try:
                return compiled(*args, **kwargs)
            finally:
                ann.pop()
        return call

    for i, layer in enumerate(transformer_layers(work.model)["predictor"]):
        layer._compiled_call_impl = labelled(layer._compiled_call_impl, f"predictor.layer.{i:02d}")


def cmd_loop(args) -> None:
    version = RUNS[args.run][0]
    work = as_first_measured(Workload(args, frames=args.frames, batch=args.batch))
    for change in VARIANTS[version]:
        change(work)
    for _ in range(10):  # compiles, then records the CUDA graphs; the later steps replay them
        work.step(Annotator(work.cuda), decode=False)
    ann, times = Annotator(work.cuda, nvtx=True), []
    if args.detailed:
        label_layers(work, ann, version)
    work.sync()
    if work.cuda:
        torch.cuda.profiler.start()  # the detailed traces begin here; nsys ignores this for the light ones
    for i in range(args.iters):
        work.sync()
        start = time.perf_counter()
        ann.push(f"step.{i}")
        work.step(ann, decode=args.detailed)  # ends with a copy to the CPU, which waits for the GPU
        ann.pop()
        times.append((time.perf_counter() - start) * 1e3)
    if work.cuda:
        torch.cuda.profiler.stop()
    name = args.run + ("-alone" if args.alone else "-detailed" if args.detailed else "")
    (args.out / f"{name}.json").write_text(json.dumps(
        {"version": version, "frames": args.frames, "batch": args.batch, "step_ms": times,
         "environment": environment(args)}, indent=1))
    print(f"{name}: median {statistics.median(times):.2f} ms per step", flush=True)


# --- report ------------------------------------------------------------------------------------------
def kind(name: str) -> str:
    if name.startswith("triton_"):
        return "fused by torch.compile"
    if "flash_fwd" in name or name.startswith("fmha"):
        return "attention"
    if "fprop" in name:
        return "convolution"
    if any(s in name for s in ("gemm", "gemvx", "splitKreduce")):
        return "matrix multiply"
    return "other small kernels"


def read_trace(path: Path) -> list[dict]:
    """One entry per step: its GPU operations and its launch calls, each with the stage that issued them.

    A GPU operation runs later than the call that launched it, so it is matched to that call by correlation id. All
    kernels of a CUDA graph carry the id of the one call that launched the graph.
    """
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    tables = {r[0] for r in db.execute("select name from sqlite_master where type = 'table'")}
    ranges = db.execute("select start, end, coalesce(n.text, s.value) from NVTX_EVENTS n left join StringIds s "
                        "on s.id = n.textId where end is not null order by start").fetchall()
    steps = [(a, b) for a, b, text in ranges if text and re.fullmatch(r"step\.\d+", text)]
    stages = [r for r in ranges if r[2] in GPU_STAGES]
    if not steps:
        raise ValueError("no steps in the trace")

    def find(starts, spans, t):
        i = bisect_right(starts, t) - 1
        return i if i >= 0 and t <= spans[i][1] else None

    step_starts, stage_starts = [s[0] for s in steps], [s[0] for s in stages]
    out = [{"ops": [], "launches": []} for _ in steps]
    owner, launched, seen = {}, {}, set()
    for start, end, correlation, name in db.execute(
            "select r.start, r.end, r.correlationId, s.value from CUPTI_ACTIVITY_KIND_RUNTIME r "
            "join StringIds s on s.id = r.nameId where s.value like '%Launch%' or s.value like '%Memcpy%' "
            "or s.value like '%Memset%' order by r.start"):
        i = find(step_starts, steps, start)
        if i is None:
            continue
        j = find(stage_starts, stages, start)
        owner[correlation] = (i, stages[j][2] if j is not None else "other")
        if "Launch" in name:
            launched[correlation] = name.startswith("cudaGraph")
            out[i]["launches"].append({"stage": owner[correlation][1], "us": (end - start) / 1e3})

    def add(query, describe):
        for start, end, correlation, extra in db.execute(query):
            if correlation in owner:
                i, stage = owner[correlation]
                name, group = describe(extra)
                if group != "copies and fills":  # a CUDA graph can show its copies without its kernels
                    seen.add(correlation)
                out[i]["ops"].append({"stage": stage, "name": name, "kind": group, "ts": start / 1e3,
                                      "us": (end - start) / 1e3, "graph": launched.get(correlation, False)})

    if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
        add("select k.start, k.end, k.correlationId, s.value from CUPTI_ACTIVITY_KIND_KERNEL k "
            "join StringIds s on s.id = k.demangledName", lambda name: (name, kind(name)))
    for what in ("MEMCPY", "MEMSET"):
        if f"CUPTI_ACTIVITY_KIND_{what}" in tables:
            add(f"select start, end, correlationId, '{what.lower()}' from CUPTI_ACTIVITY_KIND_{what}",
                lambda name: (name, "copies and fills"))
    if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" in tables:
        add("select start, end, correlationId, 'CUDA graph' from CUPTI_ACTIVITY_KIND_GRAPH_TRACE",
            lambda name: (name, "whole CUDA graphs"))
    db.close()
    if not all(s["ops"] for s in out):
        raise ValueError("steps without GPU work in the trace")
    if missing := len(launched.keys() - seen):
        raise ValueError(f"{missing} of {len(launched)} launches have no kernels in the trace")
    return out


def summary(steps: list[dict], stage: str | None = None) -> dict:
    """Medians over the steps. Span: first GPU operation to the last. Busy: the part of it with something running."""
    rows = []
    for step in steps:
        ops = [o for o in step["ops"] if stage in (None, o["stage"])]
        calls = [c for c in step["launches"] if stage in (None, c["stage"])]
        span = max(o["ts"] + o["us"] for o in ops) - min(o["ts"] for o in ops) if ops else 0.0
        busy = busy_us(ops)
        graphs = sum(o["kind"] == "whole CUDA graphs" for o in ops)
        copies = sum(o["kind"] == "copies and fills" for o in ops)
        rows.append({"launch calls": len(calls), "launch ms": sum(c["us"] for c in calls) / 1e3,
                     "kernels": len(ops) - graphs - copies, "graphs": graphs, "copies": copies,
                     "span ms": span / 1e3, "busy ms": busy / 1e3, "idle ms": (span - busy) / 1e3,
                     "busy %": 100 * busy / span if span else 0.0})
    middle = {k: statistics.median(r[k] for r in rows) for k in rows[0]}
    counts = ("launch calls", "kernels", "graphs", "copies")
    return {k: round(v) if k in counts else float(v) for k, v in middle.items()}


def layers_by_order(steps: list[dict], run: str) -> list[dict]:
    """GPU time of every layer of the sped-up model, from the order of the kernels inside the CUDA graphs.

    A layer has one attention kernel and 4 matrix multiplies around it (query, key, value, output), then those of its
    MLP. The additions and norms that torch.compile fused between two parts are counted with the part that follows.
    """
    out = []
    for stage in ("x_encoder", "predictor", "y_encoder"):
        times, counts = defaultdict(list), defaultdict(list)
        for step in steps:
            ops = sorted((o for o in step["ops"] if o["graph"] and o["stage"] == stage and o["kind"] != "copies and fills"),
                         key=lambda o: o["ts"])
            multiplies = [o["kind"] == "matrix multiply" and "splitKreduce" not in o["name"] for o in ops]
            layers = sum(o["kind"] == "attention" for o in ops)
            if not layers or sum(multiplies) % layers:
                break  # not the structure described above: leave this stage out
            per_layer, done, part = sum(multiplies) // layers, 0, Counter()
            number = Counter()
            for o, multiply in zip(ops, multiplies):
                layer, position = divmod(done, per_layer)
                key = ("after", "") if layer == layers else (f"{layer:02d}", "attention" if position < 4 else "mlp")
                part[key] += o["us"]
                number[key] += 1
                done += multiply
            for key in part:
                times[key].append(part[key])
                counts[key].append(number[key])
        out += [{"trace": run, "stage": stage, "layer": layer, "part": part, "kernels": round(statistics.median(counts[layer, part])),
                 "gpu_us": round(statistics.median(us), 2)} for (layer, part), us in times.items()]
    return out


def content(steps: list[dict]) -> Counter:
    """What one step runs on the GPU: how often each kernel, copy or graph appears in each stage."""
    counts = Counter((o["stage"], o["name"]) for step in steps for o in step["ops"])
    return Counter({key: n / len(steps) for key, n in counts.items()})


def compare_detailed(out: Path, traces: dict) -> str | None:
    """Do the detailed traces show the same GPU work as the light ones, and how much slower are they?"""
    rows = []
    for run in traces:
        path = out / f"{run}-detailed.sqlite"
        if not path.exists():
            continue
        try:
            detailed = read_trace(path)
        except (sqlite3.Error, ValueError) as e:
            rows.append([run, f"unusable: {e}"] + [None] * 4)
            continue
        light, full = content(traces[run]), content(detailed)
        differ = [key for key in light.keys() | full.keys() if light[key] != full[key]]
        a, b = summary(traces[run]), summary(detailed)
        rows.append([run, "the same" if not differ else f"{len(differ)} of {len(light.keys() | full.keys())} names differ",
                     a["span ms"], b["span ms"], a["busy ms"], b["busy ms"]])
    if not rows:
        return None
    return "## Detailed traces\n\n" + table(
        ["trace", "GPU work per step", "light: span ms", "detailed: span ms", "light: busy ms", "detailed: busy ms"], rows) \
        + "\n\nThe detailed traces are for looking at. No number outside this table comes from them."


def cmd_check(args) -> None:
    try:
        steps = read_trace(args.out / f"{args.run}-detailed.sqlite")
    except (sqlite3.Error, ValueError) as e:
        raise SystemExit(f"incomplete trace: {e}")
    print(f"{args.run}-detailed: complete, {summary(steps)['kernels']} kernels per step", flush=True)


def cmd_report(args) -> None:
    traces, times = {}, {}
    for run in RUNS:
        for name in (run, f"{run}-alone"):
            if (path := args.out / f"{name}.json").exists():
                times[name] = json.loads(path.read_text())
        if (path := args.out / f"{run}.sqlite").exists():
            try:
                traces[run] = read_trace(path)
            except (sqlite3.Error, ValueError) as e:
                print(f"!!! {path.name}: {e}", flush=True)
    if not traces:
        raise SystemExit("no usable trace found")
    parts = ["# Nsight Systems: original and sped-up model"]
    if times:
        first = next(iter(times.values()))
        env = first["environment"]
        parts.append(f"{first['frames']} frames, batch {first['batch']}, 4 candidate texts, on {env.get('gpu', env['device'])}. "
                     "Model only, without video decoding. Every number is the median over the traced steps.")

    def step_ms(name):
        return statistics.median(times[name]["step_ms"]) if name in times else None

    whole = {run: summary(steps) for run, steps in traces.items()}
    alone = {run: run.replace("kernels", "graphs-alone") for run in WITH_KERNELS}  # the same program, traced in two ways
    rows = [[RUNS[run][1], step_ms(alone.get(run, f"{run}-alone")), step_ms(run),
             *s.values()] for run, s in whole.items()]
    parts.append("## Whole model\n\n" + table(
        ["version", "ms without Nsight", "ms with Nsight", *next(iter(whole.values()))], rows) + "\n\n"
        "Launch calls are requests from the CPU to start a kernel or a whole CUDA graph, and launch ms is the CPU time "
        "they take. Nsight slows every launch, so take speed from the column without Nsight. Tracing each kernel "
        "inside a CUDA graph slows the graph down too: take idle time from the row with whole graphs, and kernel "
        "counts and times from the row with every kernel.")

    stage_rows = [{"trace": run, "stage": stage} | summary(steps, stage)
                  for run, steps in traces.items() for stage in GPU_STAGES]
    write_csv(args.out / "stages.csv", [{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}
                                        for r in stage_rows])
    for run in traces:
        mine = [r for r in stage_rows if r["trace"] == run]
        parts.append(f"## Stages: {RUNS[run][1].lower()}\n\n" + table(list(mine[0])[1:], [list(r.values())[1:] for r in mine]))

    kernels = []
    for run, steps in traces.items():
        groups = defaultdict(list)
        for step in steps:
            for o in step["ops"]:
                groups[o["stage"], o["kind"], o["name"]].append(o["us"])
        kernels += [{"trace": run, "stage": stage, "kind": group, "name": name,
                     "calls_per_step": round(len(us) / len(steps), 1), "us_per_step": round(sum(us) / len(steps), 2),
                     "mean_us": round(statistics.fmean(us), 2), "max_us": round(max(us), 2)}
                    for (stage, group, name), us in groups.items()]
    kernels.sort(key=lambda r: (list(RUNS).index(r["trace"]), -r["us_per_step"]))
    write_csv(args.out / "kernels.csv", kernels)

    # One line per trace, so that runs at different input sizes can be put side by side.
    write_csv(args.out / "whole.csv", [
        {"trace": run, "frames": times[run]["frames"], "batch": times[run]["batch"],
         "ms_without_nsight": round(step_ms(alone.get(run, f"{run}-alone")) or 0, 3) or None} | {k: round(v, 3) for k, v in whole[run].items()}
        | {f"{group}: ms": round(sum(r["us_per_step"] for r in kernels if (r["trace"], r["kind"]) == (run, group)) / 1e3, 3)
           for group in KINDS} for run in traces if run in times])

    shown = [run for run in WITH_KERNELS if run in traces]
    if layers := [row for run in shown for row in layers_by_order(traces[run], run)]:
        write_csv(args.out / "layers.csv", layers)
        by_part = defaultdict(list)
        for row in layers:
            if row["part"]:
                by_part[row["trace"], row["stage"], row["part"]].append(row["gpu_us"])
        parts.append("## Layers of the sped-up model\n\n" + table(
            ["trace", "stage", "part", "layers", "median us", "shortest us", "longest us"],
            [[*key, len(us), statistics.median(us), min(us), max(us)] for key, us in by_part.items()]) + "\n\n"
            "GPU time per layer, worked out from the order of the kernels. Every layer is in layers.csv. The first "
            "layer of the X-Encoder also holds the patch embedding.")

    compared = [run for run in ("original", *shown) if run in traces]
    rows = []
    for group in KINDS:
        row = [group]
        for run in compared:
            mine = [r for r in kernels if r["trace"] == run and r["kind"] == group]
            row += [sum(r["calls_per_step"] for r in mine), sum(r["us_per_step"] for r in mine) / 1e3]
        if any(row[1:]):
            rows.append(row)
    if compared:
        heads = [f"{run}: {x}" for run in compared for x in ("count", "ms")]
        parts.append("## What the GPU runs, per step\n\n" + table(["type", *heads], rows))
    for run in compared:
        top = [r for r in kernels if r["trace"] == run][:15]
        parts.append(f"## Longest kernels: {RUNS[run][1].lower()}\n\n" + table(
            ["stage", "name", "calls per step", "us per step", "mean us"],
            [[r["stage"], r["name"].removeprefix("void ")[:90], r["calls_per_step"], r["us_per_step"], r["mean_us"]]
             for r in top]))
    if any(whole[run]["graphs"] for run in shown):
        parts.append("Warning: nsys traced CUDA graphs as whole blocks in the trace that should show every kernel, so "
                     "the sped-up kernel counts above are incomplete.")
    if detailed := compare_detailed(args.out, traces):
        parts.append(detailed)
    text = "\n\n".join(parts) + "\n"
    (args.out / "nsight.md").write_text(text)
    print(text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["loop", "check", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", choices=list(RUNS), default="original", help="loop, check: which trace this is")
    p.add_argument("--alone", action="store_true", help="loop: not under nsys, for the true time")
    p.add_argument("--detailed", action="store_true", help="loop: label the layers and decode the video, for looking at")
    p.add_argument("--config", default="configs/cluster.yaml")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--video", default="examples/sample.mp4")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--architecture-validation", action="store_true", help="random weights; timing only")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(format="%(message)s", stream=sys.stderr, level=logging.WARNING)
    {"loop": cmd_loop, "check": cmd_check, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
