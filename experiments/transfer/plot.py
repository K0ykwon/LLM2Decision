"""Draw accuracy at every depth with the preselected and 75% cuts marked."""

import csv
from pathlib import Path

from panel import MODELS, cuts

ROOT = Path(__file__).resolve().parent
TITLES = [
    "Qwen2.5 0.5B",
    "Qwen2.5 1.5B",
    "Qwen2.5 3B",
    "Pythia 70M",
    "GPT-2",
    "SmolLM2 135M",
]
INK, GRAY, BLUE, ORANGE, TEAL = "#102c43", "#486277", "#3157ae", "#b54920", "#007767"


def draw():
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 658" width="1080" height="658">',
        "<title>Accuracy by retained decoder depth for six backbones</title>",
        '<rect width="1080" height="658" fill="#f7f9fa"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]

    def label(x, y, s, size=15, fill=GRAY, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{s}</text>'
        )

    def line(x, y, x1, y1, color, w=1, dash="none"):
        svg.append(
            f'<path d="M{x} {y}L{x1} {y1}" stroke="{color}" stroke-width="{w}" stroke-dasharray="{dash}"/>'
        )

    def dot(x, y):
        svg.append(
            f'<circle cx="{x}" cy="{y}" r="6" stroke="white" stroke-width="1.5" fill="{TEAL}"/>'
        )

    def square(x, y):
        svg.append(
            f'<rect x="{x - 6.5}" y="{y - 6.5}" width="13" height="13" fill="white" stroke="{ORANGE}" stroke-width="2"/>'
        )

    label(30, 40, "Accuracy by retained depth", 27, INK, 700)
    label(
        30,
        67,
        "288 questions per model    /    3 balanced English tasks    /    Accuracy (%)",
        16,
    )
    line(31, 100, 58, 100, BLUE, 3)
    label(68, 105, "Decision head at each block", 16)
    line(331, 100, 361, 100, INK, 2, "6 4")
    label(372, 105, "Full one-token LM", 16)
    dot(584, 100)
    label(601, 105, "Automatic cut", 16)
    square(794, 100)
    label(812, 105, "75% cut", 16)
    for j, (key, (total, k)) in enumerate(MODELS.items()):
        x0 = 15 + 354 * (j % 3)
        y0 = 126 + 242 * (j // 3)
        with (ROOT / "scores" / f"{key}.csv").open() as f:
            rows = list(csv.DictReader(f))

        def pct(c, rows=rows):
            return sum(int(r[c]) for r in rows) * 100 / len(rows)

        def x(i, x0=x0, total=total):
            return round(x0 + 46 + 271 * (i - 1) / (total - 1), 1)

        def y(p, y0=y0):
            return round(y0 + 191 - 2.82 * (p - 40), 1)

        svg.append(
            f'<rect x="{x0}" y="{y0}" width="342" height="230" fill="white" rx="8"/>'
        )
        label(x0 + 16, y0 + 29, TITLES[j], 18, INK, 700)
        label(x0 + 317, y0 + 29, f"{k}/{total}", 16, TEAL, 700, "end")
        for t in (40, 50, 60, 70, 80, 90):
            line(x(1), y(t), x(total), y(t), "#a2b5c2" if t == 50 else "#e1e8ee")
            label(x0 + 36, y(t) + 4, str(t), 12, GRAY, 400, "end")
        for d in (1, total // 2, total):
            label(x(d), y0 + 214, str(d), 13, GRAY, 400, "middle")
        line(x(1), y(pct("lm")), x(total), y(pct("lm")), INK, 1.7, "6 4")
        points = " ".join(f"{x(d)},{y(pct(f'd{d}'))}" for d in range(1, total + 1))
        svg.append(
            f'<polyline points="{points}" fill="none" stroke="{BLUE}" stroke-width="2.6" stroke-linejoin="round"/>'
        )
        d = cuts(key)["ratio"]
        square(x(d), y(pct(f"d{d}")))
        dot(x(k), y(pct(f"d{k}")))
    label(
        30,
        638,
        "Horizontal axis shows retained blocks. Pythia’s two cuts coincide. Dashed lines show full-LM accuracy.",
        15,
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "depths.svg").write_text(draw())
