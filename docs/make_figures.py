"""Regenerate docs/images/*.svg. The chart needs the JSON of a real run:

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


if __name__ == "__main__":
    attention_mask()
    if len(sys.argv) > 1:
        selective_decoding(json.loads(Path(sys.argv[1]).read_text()))
