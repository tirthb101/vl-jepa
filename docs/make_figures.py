"""Regenerate docs/images/*.svg. The profiling charts read docs/data/profiling.json. The streaming chart needs the JSON
of a real run:

    uv run python main.py --mode streaming --video examples/sample.mp4 --selective-decoding \
        --candidates "playing guitar" "playing basketball" "cooking" "a train arriving" --output outputs/doc.json
    uv run python docs/make_figures.py outputs/doc.json
"""

import json
import sys
from pathlib import Path

OUT = Path(__file__).parent / "images"
INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e7e7e7", "#257de0"
FONT = "font-family='system-ui, -apple-system, Segoe UI, sans-serif'"


def text(x, y, s, size=13, color=INK, anchor="start", extra=""):
    return f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' fill='{color}' text-anchor='{anchor}' {extra}>{s}</text>"


def save(name, width, height, body, label):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' role='img' aria-label='{label}' {FONT}>"
        f"<rect width='{width}' height='{height}' rx='8' fill='#ffffff'/>" + "\n".join(body) + "</svg>\n")


def attention_mask():
    kinds = ["V"] * 5 + ["Q"] * 3 + ["P"] * 2
    n, cell = len(kinds), 26
    body = []
    panels = [("Llama as trained: causal", lambda r, c: c <= r and kinds[c] != "P"),
              ("VL-JEPA predictor: bidirectional", lambda r, c: kinds[c] != "P")]
    for k, (title, allowed) in enumerate(panels):
        x0, y0 = 80 + k * 390, 96
        body.append(text(x0, 32, title, 16, extra="font-weight='600'"))
        body.append(text(x0 + n * cell / 2, 58, "looks at", 12, MUTED, "middle"))
        body.append(text(x0 - 48, y0 + n * cell / 2, "token", 12, MUTED, "middle",
                         f"transform='rotate(-90 {x0 - 48} {y0 + n * cell / 2})'"))
        for i, kind in enumerate(kinds):
            mid = i * cell + cell / 2
            body.append(text(x0 + mid, y0 - 10, kind, 12, MUTED, "middle"))
            body.append(text(x0 - 16, y0 + mid + 4, kind, 12, MUTED, "middle"))
            for c in range(n):
                fill = BLUE if allowed(i, c) else GRID
                body.append(f"<rect x='{x0 + c * cell + 1}' y='{y0 + i * cell + 1}' width='{cell - 2}' "
                            f"height='{cell - 2}' rx='3' fill='{fill}'/>")
    y = 96 + n * cell + 34
    for x, fill, label in ((80, BLUE, "may look at"), (200, GRID, "blocked")):
        body.append(f"<rect x='{x}' y='{y - 12}' width='14' height='14' rx='3' fill='{fill}'/>")
        body.append(text(x + 21, y, label, 13))
    body.append(text(300, y, "V visual token    Q query token    P padding (its output is never used)", 13, MUTED,
                     extra="xml:space='preserve'"))
    save("attention-mask.svg", 780, y + 24, body, "Causal and bidirectional attention masks")


def selective_decoding(run):
    events, threshold = run["events"], 0.12
    W, H, L, R, T, B = 900, 380, 60, 20, 96, 50
    t_max, y_max = 32.0, 0.30
    X = lambda t: L + t / t_max * (W - L - R)  # noqa: E731
    Y = lambda v: H - B - v / y_max * (H - T - B)  # noqa: E731
    body = [text(L, 30, "Change score over a video with three scene cuts", 16, extra="font-weight='600'"),
            text(L, 50, "Variance of the last four embeddings, plotted at the end of each window", 13, MUTED)]
    for v in (0, 0.1, 0.2, 0.3):
        body += [f"<line x1='{L}' x2='{W - R}' y1='{Y(v):.1f}' y2='{Y(v):.1f}' stroke='{GRID}'/>",
                 text(L - 8, Y(v) + 4, f"{v:.1f}", 12, MUTED, "end")]
    for t in range(0, 33, 4):
        body.append(text(X(t), H - B + 20, f"{t} s", 12, MUTED, "middle"))
    for cut in (8, 16, 24):
        body.append(f"<line x1='{X(cut):.1f}' x2='{X(cut):.1f}' y1='{T - 8}' y2='{H - B}' stroke='#9c9c9c'/>")
    for i, scene in enumerate(("guitar", "basketball", "cooking", "train")):
        body.append(text(X(i * 8 + 4), T - 14, scene, 13, INK, "middle"))
    body += [f"<line x1='{L}' x2='{W - R}' y1='{Y(threshold):.1f}' y2='{Y(threshold):.1f}' stroke='{MUTED}' "
             "stroke-dasharray='5 4'/>", text(L + 6, Y(threshold) - 7, "threshold 0.12", 12, MUTED)]
    points = " ".join(f"{X(e['end_s']):.1f},{Y(e['change_score']):.1f}" for e in events)
    body.append(f"<polyline points='{points}' fill='none' stroke='{BLUE}' stroke-width='2' stroke-linejoin='round'/>")
    for e in events:
        if e["decoded"]:
            body.append(f"<circle cx='{X(e['end_s']):.1f}' cy='{Y(e['change_score']):.1f}' r='6' fill='{BLUE}' "
                        "stroke='#ffffff' stroke-width='2'/>")
    body += [f"<circle cx='{W - 250}' cy='46' r='6' fill='{BLUE}'/>",
             text(W - 238, 50, f"decode ({run['decodes']} in {run['windows']} windows)", 13)]
    save("selective-decoding.svg", W, H, body, "Change score over time with decode points")


def bars(name, title, subtitle, rows, label_width, note=""):
    """rows: (label, value, printed value, highlighted)"""
    W, T, step = 780, 72, 32
    scale = (W - label_width - 120) / max(r[1] for r in rows)
    body = [text(24, 30, title, 16, extra="font-weight='600'"), text(24, 50, subtitle, 13, MUTED)]
    for i, (label, value, shown, hot) in enumerate(rows):
        y, width = T + i * step, max(1.5, value * scale)
        body += [text(label_width - 10, y + 15, label, 13, anchor="end"),
                 f"<rect x='{label_width}' y='{y}' width='{width:.1f}' height='21' rx='3' fill='{BLUE if hot else '#bdbbb2'}'/>",
                 text(label_width + width + 8, y + 15, shown, 13)]
    height = T + len(rows) * step + (28 if note else 8)
    if note:
        body.append(text(label_width, height - 14, note, 12, MUTED))
    save(name, W, height, body, title)


def profile_stages(rows):
    names = {"decode_video": "Decode video (CPU)", "preprocess": "Prepare frames (CPU)", "copy_to_gpu": "Copy to GPU",
             "x_encoder": "X-Encoder", "query_embed": "Query encoder (CPU)", "predictor": "Predictor",
             "y_encoder": "Y-Encoder", "rank": "Rank"}
    bars("profile-stages.svg", "Decoding the video takes three quarters of the time",
         "Milliseconds per clip: 8 frames, batch 1, 4 candidate texts",
         [(names[r["stage"]], r["ms"], f"{r['ms']:.1f}", r["stage"] == "decode_video") for r in rows], 180)


def profile_speedups(rows):
    names = {"as shipped": "Code as shipped", "position tables once + torch.compile": "Tables once + torch.compile",
             "position tables once": "Position tables once", "cached texts": "Cached texts"}
    rows = sorted((r for r in rows if (r["frames"], r["batch"]) == (8, 1)), key=lambda r: -r["ms"])
    bars("profile-speedups.svg", "torch.compile cuts model time by more than half",
         "Milliseconds per clip without decoding: 8 frames, batch 1, 4 candidate texts",
         [(names.get(r["version"], r["version"]), r["ms"], f"{r['ms']:.1f}" + (" or less" if r["slowed"] else ""),
           "compile" in r["version"]) for r in rows], 230, "Or less: leftover profiler overhead slowed these runs.")


def profile_grid(rows):
    frames, batches = sorted({r["frames"] for r in rows}), sorted({r["batch"] for r in rows})
    best = {f: max(r["frames_per_s"] for r in rows if r["frames"] == f and r["fits"]) for f in frames}
    peak, L, T, cw, ch = max(best.values()), 128, 100, 78, 38
    body = [text(24, 30, "The GPU is most productive with about 64 frames in total", 16, extra="font-weight='600'"),
            text(24, 50, "Video frames processed per second, fp16. Outlined: best batch size for each clip length", 13, MUTED),
            text(24, T - 12, "Frames per clip", 12, MUTED)]
    body += [text(L + i * cw + 36, T - 12, f"batch {b}", 12, anchor="middle") for i, b in enumerate(batches)]
    body += [text(L - 14, T + i * ch + 21, f, 13, anchor="end") for i, f in enumerate(frames)]
    for r in rows:
        x, y = L + batches.index(r["batch"]) * cw, T + frames.index(r["frames"]) * ch
        value = r.get("frames_per_s", 0)
        border = INK if value == best[r["frames"]] else "none" if r["fits"] else "#c9c7bf"
        body += [f"<rect x='{x}' y='{y}' width='72' height='32' rx='4' fill='{BLUE}' stroke='{border}' stroke-width='1.8' "
                 f"fill-opacity='{0.05 + 0.5 * value / peak if value else 0:.2f}'/>",
                 text(x + 36, y + 21, f"{value:.0f}" if value else "full", 13, anchor="middle")]
    height = T + len(frames) * ch + 30
    body.append(text(L, height - 12, "Full: out of memory. 64 frames at batch 128 was therefore not tried.", 12, MUTED))
    save("profile-grid.svg", 780, height, body, "Frames per second for each clip length and batch size")


if __name__ == "__main__":
    attention_mask()
    profile = json.loads((Path(__file__).parent / "data" / "profiling.json").read_text())
    profile_stages(profile["stages"])
    profile_grid(profile["grid_fp16"])
    profile_speedups(profile["speedups"])
    if len(sys.argv) > 1:
        selective_decoding(json.loads(Path(sys.argv[1]).read_text()))
