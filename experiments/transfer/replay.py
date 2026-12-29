"""Replay paired transfer comparisons without downloading models or datasets."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from panel import MODELS, ROOT, SEED, SOURCES, cuts


def tabulate(key, path):
    with path.open() as f:
        source = list(csv.DictReader(f))
    strata = [(r["task"], int(r["stratum"])) for r in source]
    assert Counter(strata) == Counter({(t, y): 48 for t in SOURCES for y in range(2)})
    L, k = MODELS[key]
    matrix = np.asarray(
        [[int(r["lm"])] + [int(r[f"d{d}"]) for d in range(1, L + 1)] for r in source]
    )
    assert np.isin(matrix, [0, 1]).all()
    arms = {name: matrix[:, 0 if name == "lm" else d] for name, d in cuts(key).items()}
    arms["uniform"] = matrix[:, 1:L].mean(axis=1)
    arms["neighbors"] = matrix[:, [k - 1, k + 1]].mean(axis=1)
    return strata, arms


def draws(strata):
    rng = np.random.default_rng(SEED)
    weights = np.empty((20000, len(strata)), dtype=np.uint8)
    for group in sorted(set(strata)):
        ix = [i for i, g in enumerate(strata) if g == group]
        weights[:, ix] = rng.multinomial(
            len(ix), np.full(len(ix), 1.0 / len(ix)), len(weights)
        )
    return weights.astype(float) / len(strata)


def summarize(root):
    full = []
    names = []
    strata = None
    for key in MODELS:
        tags, arms = tabulate(key, root / (key + ".csv"))
        if strata is not None:
            assert tags == strata
        strata = tags
        full.append(np.column_stack(list(arms.values())))
        names = list(arms)
    # Resample questions jointly. The Qwen-only breakdown is exploratory.
    qwen = np.mean(
        [a for key, a in zip(MODELS, full, strict=True) if key.startswith("q")], axis=0
    )
    full.extend([qwen, np.mean(full, axis=0)])
    weights = draws(strata)
    report = []
    for key, a in zip([*MODELS, "qwen_macro", "macro"], full, strict=True):
        delta = a[:, names.index("auto"), None] - a
        ci = np.quantile(weights @ delta, [0.025, 0.975], axis=0)
        for j, n in enumerate(names):
            report.append(
                dict(
                    model=key,
                    arm=n,
                    depth=cuts(key).get(n, "") if key in MODELS else "",
                    accuracy=a[:, j].mean(),
                    **{
                        task: a[[t == task for t, _ in strata], j].mean()
                        for task in SOURCES
                    },
                    auto_minus_arm=delta[:, j].mean(),
                    low=ci[0, j],
                    high=ci[1, j],
                )
            )
    return report


def perf(folder):
    rows = []
    for key in MODELS:
        for arm, d in cuts(key).items():
            x = json.loads((folder / f"{key}-{arm}.json").read_text())
            assert (x["key"], x["arm"], x["depth"]) == (key, arm, d)
            s = x.pop("samples")
            times = [t["ms"] for t in s]
            assert len(s) == 9 and all(t > 0 for t in times)
            assert [t["index"] for t in s] == [
                i + j for i in range(3) for j in (0, 96, 192)
            ]
            assert np.allclose(
                [x["p50_ms"], x["p95_ms"], x["qps"]],
                [np.median(times), np.percentile(times, 95), 1000 / np.mean(times)],
            )
            if arm == "lm":
                base = x
            x.update(
                agree=sum(t["agree"] for t in s),
                speedup=base["p50_ms"] / x["p50_ms"],
                rss_saved=1 - x["peak_rss"] / base["peak_rss"],
                payload_saved=1 - x["weights"] / base["weights"],
            )
            rows.append(x)
    return rows


def rotation(folder):
    """Replay the supplementary order-balanced timings, independent of RSS."""
    report = []
    order = ("lm", "auto", "ratio")
    for key in MODELS:
        record = json.loads((folder / f"{key}.json").read_text())
        assert record["key"] == key and record["threads"] == 4
        expected = [
            (r + 96 * t, order[(j + r + t) % 3])
            for r in range(3)
            for t in range(3)
            for j in range(3)
        ]
        samples = record["samples"]
        assert [(x["index"], x["arm"]) for x in samples] == expected
        times = {
            a: np.asarray([x["ms"] for x in samples if x["arm"] == a]) for a in order
        }
        for arm, t in times.items():
            assert len(t) == 9 and np.isfinite(t).all() and np.all(t > 0)
            assert np.isclose(np.median(t), record["p50_ms"][arm])
            report.append(
                {
                    "key": key,
                    "arm": arm,
                    "depth": cuts(key)[arm],
                    "p50_ms": np.median(t),
                    "p95_ms": np.percentile(t, 95),
                    "qps": 1000 / np.mean(t),
                    "speedup": np.median(times["lm"]) / np.median(t),
                    "paired_median_ratio": np.median(times["lm"] / t),
                    "faster_count": int((t < times["lm"]).sum()),
                    "agree": sum(s["agree"] for s in samples if s["arm"] == arm),
                }
            )
    return report


def save(f, rows):
    with f.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()}
            )


def verify(path, rows):
    with path.open() as f:
        stored = list(csv.DictReader(f))
    for i, (ref, row) in enumerate(zip(stored, rows, strict=True), start=2):
        if ref.keys() != row.keys():
            raise ValueError(f"Column mismatch in {path}")
        for name, value in row.items():
            ok = (
                np.isclose(float(ref[name]), value, rtol=0, atol=1e-7)
                if isinstance(value, (float, np.floating))
                else ref[name] == str(value)
            )
            if not ok:
                raise ValueError(f"{path}:{i} {name} expected {ref[name]}, got {value}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, default=ROOT / "scores")
    p.add_argument("--timings", type=Path, default=ROOT / "timings")
    p.add_argument("--rotated", type=Path, help="Optional order-balanced timings")
    p.add_argument("--out", type=Path)
    p.add_argument("--accuracy-only", action="store_true", help="Skip timings")
    p.add_argument("--verify", action="store_true", help="Check the committed tables")
    args = p.parse_args()
    summary = summarize(args.scores)
    speed = [] if args.accuracy_only else perf(args.timings)
    rotated = []
    if not args.accuracy_only:
        folder = args.rotated or (
            ROOT / "rotated" if args.timings == ROOT / "timings" else None
        )
        if folder is not None:
            rotated = rotation(folder)
    print("Accuracy (%)")
    print("model", *[r["arm"] for r in summary if r["model"] == "macro"])
    for k in [*MODELS, "qwen_macro", "macro"]:
        print(k, *[round(100 * r["accuracy"], 2) for r in summary if r["model"] == k])
    print("Automatic minus controls, macro pp and paired 95% intervals")
    for r in summary:
        if r["model"] == "macro":
            print(
                r["arm"],
                *[round(100 * r[c], 2) for c in ("auto_minus_arm", "low", "high")],
            )
    if speed:
        print(
            "Selected depth, median speedup, peak RSS reduction (%), model tensor reduction (%)"
        )
    for row in speed:
        if row["arm"] == "auto":
            print(
                row["key"],
                row["depth"],
                round(row["speedup"], 2),
                round(100 * row["rss_saved"], 1),
                round(100 * row["payload_saved"], 1),
            )
    if args.verify:
        verify(ROOT / "accuracy.csv", summary)
        if speed:
            verify(ROOT / "resources.csv", speed)
        if rotated:
            verify(ROOT / "rotated.csv", rotated)
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        save(args.out / "accuracy.csv", summary)
        if speed:
            save(args.out / "resources.csv", speed)
        if rotated:
            save(args.out / "rotated.csv", rotated)
