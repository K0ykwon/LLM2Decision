"""Fit the original topic-balanced heads at every depth. No evaluation inputs."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from llm2decision.hf import find_blocks
from llm2decision.hf_calibration import LANGS, _readouts, _states, fit_items, tokens


def fit_all(model_path, target, dtype):
    start = time.monotonic()
    model = AutoModel.from_pretrained(
        model_path, local_files_only=True, torch_dtype=dtype, use_safetensors=True
    ).eval()
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    items = fit_items()
    records = [tokens(tok, item["q"][lang], lang) for item in items for lang in LANGS]
    _, blocks = find_blocks(model)
    print(model_path, model.dtype, len(blocks), len(records), flush=True)
    hidden, _ = _states(model, blocks, records, 8, with_gradients=False)
    w, b = _readouts(hidden, items)
    np.savez(target, delta_w=w, delta_b=b)
    print(target, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("target", type=Path)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    opt = parser.parse_args()
    torch.set_num_threads(opt.threads)
    fit_all(opt.model, opt.target, torch.float32 if opt.fp32 else "auto")
