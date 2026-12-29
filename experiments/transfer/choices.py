"""Supplement the API examples with a paired full-backbone Qwen comparison."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from evaluate import qwen
from llm2decision._runtime.panel import LANGS
from panel import MODELS, ROOT

from llm2decision.candidates import _prompt

sys.path.insert(0, str(ROOT.parents[1] / "examples"))
from candidate_trial import QUESTIONS


def compare(key, source, heads, out, workers=2):
    depth = MODELS[key][1]
    with np.load(heads, allow_pickle=False) as head:
        w = head["delta_w"][depth - 1]
        b = head["delta_b"][depth - 1]
    samples = []
    for lang in ["en", "ko"]:
        items = [(i, q, c, y) for i, (a, q, c, y) in enumerate(QUESTIONS) if a == lang]
        flat = [_prompt(q, option, lang) for _, q, c, _ in items for option in c]
        h, lm = qwen(key, source, flat, workers, lang=lang)
        score = h[:, depth - 1].astype(float) @ w + b[LANGS.index(lang)]
        offset = 0
        for i, _, c, y in items:
            end = offset + len(c)
            record = {"index": i, "lang": lang, "gold": y}
            for name, vec in [("lm", lm), ("auto", score)]:
                v = vec[offset:end]
                record[name] = v.tolist()
                record[name + "_correct"] = int(v.argmax() == y)
                record[name + "_tie"] = bool((v == v.max()).sum() > 1)
            samples.append(record)
            offset = end
    ordered = sorted(samples, key=lambda a: a["index"])
    out.write_text(json.dumps(ordered, allow_nan=False, indent=2) + "\n")
    print(
        key,
        {arm: sum(s[arm + "_correct"] for s in samples) for arm in ["lm", "auto"]},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=("q25", "q15", "q30"))
    for opt in ("source", "heads", "out"):
        p.add_argument(opt, type=Path)
    p.add_argument("--workers", type=int, default=2)
    compare(**vars(p.parse_args()))
