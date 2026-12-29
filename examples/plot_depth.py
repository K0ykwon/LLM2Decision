"""Rebuild the README plot using only the selector and the standard library."""

from pathlib import Path

from llm2decision import select_npz

ROOT = Path(__file__).resolve().parents[1]
INK = "#102d3c"
MUTED = "#486273"
TEAL = "#007465"
OCHRE = "#b24714"
BLUE = "#243cb6"


def main():
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 398" width="1000" height="398" font-family="DejaVu Sans,Arial,sans-serif">',
        "<title>Cross-language cosine similarities and selected block depths</title>",
        '<rect width="1000" height="398" fill="#f7fafb" rx="15"/>',
    ]
    add = parts.append

    def text(x, y, label, size=16, color=INK, weight=400, align="start"):
        add(
            f'<text x="{x:g}" y="{y:g}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{label}</text>'
        )

    def line(x, y, xx, yy, c, w=1, d="none"):
        add(
            f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{xx:.2f}" y2="{yy:.2f}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{d}"/>'
        )

    text(30, 38, "Qwen2.5-Instruct", 21, INK, 700)
    for x, c, name in [
        (313, OCHRE, "Contrast"),
        (475, TEAL, "Gradient"),
        (637, BLUE, "Selected depth"),
    ]:
        line(x, 31, x + 29, 31, c, 4, "5 3" if c == BLUE else "none")
        text(x + 38, 37, name, 16, c, 600)
    line(30, 61, 970, 61, "#d2dfe4")
    for key, left, label in [("q15", 72, "1.5B"), ("q30", 559, "3B")]:
        r = select_npz(ROOT / f"experiments/calibration/{key}.npz")
        n = r["blocks"]
        k = r["selected"]
        width = 407 / (n - 1)

        def x(i, left=left, width=width):
            return left + (i - 1) * width

        def y(v):
            return 310 - 189 * v

        text(left - 31, 99, label, 22, INK, 700)
        text(x(n), 99, f"Keep {k} of {n} blocks", 19, BLUE, 700, "end")
        for a in r["candidates"]:
            add(
                f'<rect x="{x(a - 0.5):.2f}" y="121" width="{width + 0.4:.2f}" height="189" fill="#ffe4b0"/>'
            )
        for v in (0, 0.5, 1):
            line(left, y(v), x(n), y(v), "#d1dee4")
            text(left - 12, y(v) + 5, str(v), 14, MUTED, 400, "end")
        for i in [1, 5, 10, 15, 20, 25] + ([28] if n == 28 else [30, 36]):
            text(
                x(i),
                334,
                str(i),
                15,
                BLUE if i == k else MUTED,
                700 if i == k else 400,
                "middle",
            )
        line(x(k), 119, x(k), 313, BLUE, 2.6, "5 4")
        for signal, c in [("D", OCHRE), ("g", TEAL)]:
            points = " ".join(
                f"{x(row['depth']):.2f},{y(row[signal]):.2f}" for row in r["profile"]
            )
            add(
                f'<polyline points="{points}" stroke="{c}" stroke-linejoin="round" stroke-linecap="round" stroke-width="3.6" fill="none"/>'
            )
            add(
                f'<circle cx="{x(k):.2f}" cy="{y(r["profile"][k - 1][signal]):.2f}" r="6" fill="{c}" stroke="#fff" stroke-width="2"/>'
            )
        text(
            left - 30,
            376,
            f"Minimum loss at blocks {r['left']}–{r['right']}",
            17,
            MUTED,
            600,
        )
        add(f'<rect x="{x(n) - 21}" y="362" width="21" height="15" fill="#ffe4b0"/>')
    add("</svg>")
    (ROOT / "docs/depth.svg").write_text("\n".join(parts) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
