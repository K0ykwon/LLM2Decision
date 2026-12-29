"""Measure an actual export and check one prediction per task after reloading."""

import argparse
import csv
import json
from pathlib import Path

import torch
from panel import MODELS, load_rows

from llm2decision import DecisionModel


def check(key, checkpoint, panel, scores, out):
    torch.set_num_threads(4)
    queries = load_rows(panel)
    with scores.open() as stream:
        rows = list(csv.DictReader(stream))
    files = [
        p for p in checkpoint.rglob("*") if p.is_file() and "__pycache__" not in p.parts
    ]
    record = {
        "key": key,
        "files": len(files),
        "export_bytes": sum(p.stat().st_size for p in files),
        "safetensors_bytes": sum(
            p.stat().st_size for p in files if p.suffix == ".safetensors"
        ),
    }
    samples = []
    with DecisionModel.from_pretrained(checkpoint) as model:
        assert model.selection == "auto"
        assert (model.total_layers, model.depth) == MODELS[key]
        record.update(depth=model.depth, params=model.num_parameters)
        for i in (0, 96, 192):
            pred = model.binary(queries[i]["q"], lang="en")
            correct = pred["positive"] == queries[i]["y"]
            ref = int(rows[i][f"d{model.depth}"])
            samples.append(
                {"index": i, "margin": pred["margin"], "agree": bool(correct == ref)}
            )
    record["samples"] = samples
    print(record, flush=True)
    out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=MODELS)
    for name in ("checkpoint", "panel", "scores", "out"):
        parser.add_argument(name, type=Path)
    check(**vars(parser.parse_args()))
