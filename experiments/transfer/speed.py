"""Time one physical configuration per process. Warm weights, batch size one."""

import argparse
import csv
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
from panel import MODELS, cuts, load_rows


def qwen(key, source, depth, head):
    from llm2decision._runtime.model import Model, Runtime
    from llm2decision._runtime.panel import prepare
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(source / "tokenizer.json"))
    runner = Runtime.__new__(Runtime)
    Model.__init__(runner, key, depth, source)
    embedding = runner.read("model.embed_tokens.weight")
    blocks = [runner.block(i, False) for i in range(depth)]
    runner.scratch = {
        k: torch.empty_like(t, dtype=torch.float32) for k, t in blocks[0].items()
    }
    params = [embedding] + [t for block in blocks for t in block.values()]
    if head is None:
        norm = runner.read("model.norm.weight")
        vocab = embedding if runner.tied else runner.read("lm_head.weight")
        params.append(norm)
        if not runner.tied:
            params.append(vocab)
    else:
        w, b = head

    def forward(text):
        prefix, suffix, pair = prepare(tok, [text], "en")
        ids = torch.tensor([prefix + suffix[0]])
        z = embedding[ids].float()
        for layer in blocks:
            for k, v in layer.items():
                runner.scratch[k].copy_(v)
            z = runner.step(z)
        final = z[0, -1]
        if head is not None:
            return float(final.double().numpy() @ w + b[0])
        final = runner.norm(final, norm.float())
        # Compute the entire vocabulary once, with bounded casting memory.
        logits = torch.cat(
            [torch.mv(weight.float(), final) for weight in vocab.split(8192)]
        )
        return (logits[pair[0]] - logits[pair[1]]).item()

    return forward, params


def generic(key, source, depth, head):
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

    from llm2decision.hf import _last, find_blocks
    from llm2decision.hf_calibration import tokens

    cfg = AutoConfig.from_pretrained(source, local_files_only=True)
    cfg.num_hidden_layers = depth
    cls = AutoModelForCausalLM if head is None else AutoModel
    model = cls.from_pretrained(
        source,
        config=cfg,
        local_files_only=True,
        torch_dtype=torch.float32 if key == "pythia" else "auto",
        use_safetensors=True,
    ).eval()
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    if depth == 1:
        blocks = model.get_submodule("h" if key == "gpt2" else "layers")
    else:
        _, blocks = find_blocks(model)
    assert len(blocks) == depth

    def forward(text):
        ids, pair = tokens(tok, text, "en")
        if head is not None:
            w, b = head
            return float(_last(model, blocks[-1], ids) @ w + b[0])
        out = model.base_model(
            input_ids=torch.tensor([ids]), use_cache=False
        ).last_hidden_state
        logits = model.get_output_embeddings()(out[:, -1]).float()
        return (logits[0, pair[0]] - logits[0, pair[1]]).item()

    return forward, list(model.parameters())


def io_bytes():
    with open("/proc/self/io") as f:
        return int(
            next(line for line in f if line.startswith("read_bytes:")).split()[1]
        )


def run(key, arm, source, heads, panel, scores, dest, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    depth = cuts(key)[arm]
    head = None
    if arm != "lm":
        with np.load(heads, allow_pickle=False) as z:
            head = (z["delta_w"][depth - 1].copy(), z["delta_b"][depth - 1].copy())
    queries = load_rows(panel)
    with scores.open() as f:
        reference = list(csv.DictReader(f))
    fn, params = (qwen if key.startswith("q") else generic)(key, source, depth, head)
    n = sum(t.numel() for t in params)
    payload = sum(t.numel() * t.element_size() for t in params)
    if head is not None:
        n += sum(t.size for t in head)
        payload += sum(t.nbytes for t in head)
    # Use equal numbers from each task. No sorting or selection by model score.
    warm = [4, 100, 196]
    idx = [i + offset for i in range(3) for offset in (0, 96, 192)]
    samples = []
    with torch.inference_mode():
        for i in warm:
            fn(queries[i]["q"])
        start_bytes = io_bytes()
        for i in idx:
            t = time.perf_counter_ns()
            margin = fn(queries[i]["q"])
            ms = (time.perf_counter_ns() - t) / 1e6
            correct = (margin > 0) == queries[i]["y"]
            agree = correct == int(reference[i]["lm" if arm == "lm" else f"d{depth}"])
            samples.append({"index": i, "ms": ms, "agree": bool(agree)})
        reads = io_bytes() - start_bytes
    times = [a["ms"] for a in samples]
    data = {
        "key": key,
        "arm": arm,
        "depth": depth,
        "threads": threads,
        "params": n,
        "weights": payload,
        "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "p50_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "qps": float(1000 / np.mean(times)),
        "read_bytes": reads,
        "samples": samples,
    }
    print(json.dumps(data), flush=True)
    dest.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=MODELS)
    p.add_argument("arm", choices=cuts("q25"))
    for name in ("source", "heads", "panel", "scores", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--threads", type=int, default=4)
    run(**vars(p.parse_args()))
