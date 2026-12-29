"""Counterbalance the three principal configurations within each task."""

import argparse
import csv
import json
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch
from panel import MODELS, cuts, load_rows
from speed import generic, io_bytes, qwen

ARMS = ("lm", "auto", "ratio")


@torch.inference_mode()
def run(key, source, heads, panel, scores, dest):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    queries = load_rows(panel)
    with scores.open() as f:
        reference = list(csv.DictReader(f))
    build = qwen if key.startswith("q") else generic
    fn = {}
    with np.load(heads, allow_pickle=False) as z:
        for arm in ARMS:
            d = cuts(key)[arm]
            head = None
            if arm != "lm":
                head = (z["delta_w"][d - 1].copy(), z["delta_b"][d - 1].copy())
            fn[arm] = build(key, source, d, head)[0]
    for task, i in enumerate((4, 100, 196)):
        for j in range(3):
            fn[ARMS[(task + j) % 3]](queries[i]["q"])
    samples = []
    before = io_bytes()
    for r in range(3):
        for t in range(3):
            i = r + 96 * t
            row = queries[i]
            # Each arm runs first, second and third once within each task.
            for j in range(3):
                arm = ARMS[(j + r + t) % 3]
                start = time.perf_counter_ns()
                margin = fn[arm](row["q"])
                ms = (time.perf_counter_ns() - start) / 1e6
                correct = (margin > 0) == row["y"]
                column = "lm" if arm == "lm" else f"d{cuts(key)[arm]}"
                samples.append(
                    {
                        "arm": arm,
                        "index": i,
                        "ms": ms,
                        "agree": bool(correct == int(reference[i][column])),
                    }
                )
    reads = io_bytes() - before
    times = {arm: median(x["ms"] for x in samples if x["arm"] == arm) for arm in ARMS}
    report = {
        "key": key,
        "threads": 4,
        "read_bytes": reads,
        "p50_ms": times,
        "samples": samples,
    }
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(key, times, reads, sum(x["agree"] for x in samples), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=MODELS)
    for name in ("source", "heads", "panel", "scores", "dest"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
