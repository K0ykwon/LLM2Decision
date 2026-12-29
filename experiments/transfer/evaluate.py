"""Run the frozen transfer evaluation. Targets are only read at scoring time."""

import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from panel import MODELS, load_rows


@torch.inference_mode()
def qwen(key, source, texts, workers, lang="en"):
    start_time = time.monotonic()
    from llm2decision._runtime.engine import Batch, Stream, advance
    from llm2decision._runtime.panel import prepare
    from tokenizers import Tokenizer

    torch.set_num_threads(1)
    tok = Tokenizer.from_file(str(source / "tokenizer.json"))
    pre, sufs, pair = prepare(tok, texts, lang)
    rows = [{"choice": pair, "suffix": s} for s in sufs]
    model = Stream(key, source_dir=source)
    prefix = torch.tensor(pre)
    emb = model.read("model.embed_tokens.weight")
    x = emb[prefix][None].float()
    order = sorted(range(len(rows)), key=lambda i: len(sufs[i]))
    batches = [
        Batch(order[i : i + 8], rows, prefix, emb) for i in range(0, len(rows), 8)
    ]
    del emb
    h = torch.empty(len(texts), model.L, model.D)
    pos = torch.arange(len(pre))[None]

    @torch.inference_mode()
    def step(batch):
        batch.z, _ = advance(model, i, batch.z, batch.pos, kv, batch.mask)
        h[batch.ii, i] = batch.last()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(model.L):
            model.layer(i)
            x, kv = advance(model, i, x, pos)
            list(pool.map(step, batches))
            model.ws[i] = None
            print("layer", i + 1, round(time.monotonic() - start_time, 1), flush=True)
    margin = model.emit(rows, h[:, -1])
    return h.numpy(), margin.numpy()


def generic(key, source, texts, workers):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from llm2decision.hf import find_blocks
    from llm2decision.hf_calibration import tokens

    torch.set_num_threads(workers)
    model = AutoModelForCausalLM.from_pretrained(
        source,
        local_files_only=True,
        torch_dtype=torch.float32 if key == "pythia" else "auto",
        use_safetensors=True,
    ).eval()
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    prompts = [tokens(tok, q, "en") for q in texts]
    _, blocks = find_blocks(model)
    states = []

    def append(_module, _args, output):
        y = output if torch.is_tensor(output) else output[0]
        states.append(y[torch.arange(len(group)), end].float().clone())

    handles = [b.register_forward_hook(append) for b in blocks]
    hidden = torch.empty(len(texts), len(blocks), model.config.hidden_size)
    raw = torch.empty(len(texts))
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i][0]))
    try:
        with torch.inference_mode():
            for start in range(0, len(order), 8):
                group = order[start : start + 8]
                ids = [prompts[i][0] for i in group]
                end = torch.tensor(list(map(len, ids))) - 1
                batch = torch.nn.utils.rnn.pad_sequence(
                    [torch.tensor(i) for i in ids], batch_first=True
                )
                states.clear()
                output = model.base_model(
                    input_ids=batch, use_cache=False
                ).last_hidden_state
                final = output[torch.arange(len(group)), end]
                pair = torch.tensor([prompts[i][1] for i in group])
                logits = model.get_output_embeddings()(final).float().gather(1, pair)
                raw[group] = logits[:, 0] - logits[:, 1]
                hidden[group] = torch.stack(states, dim=1)
                if start % 48 == 0:
                    print("row", start, round(time.monotonic() - START, 1), flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return hidden.numpy(), raw.numpy()


def run(key, source, heads, panel, dest, workers):
    rows = load_rows(panel)
    texts = [r["q"] for r in rows]
    with np.load(heads, allow_pickle=False) as z:
        w, b = z["delta_w"], z["delta_b"][:, 0]
    assert w.shape[0] == MODELS[key][0]
    h, lm = (qwen if key.startswith("q") else generic)(key, source, texts, workers)
    margins = np.einsum("nld,ld->nl", h, w) + b
    assert np.isfinite(margins).all() and np.isfinite(lm).all()
    with dest.open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["task", "stratum", "lm"] + [f"d{i + 1}" for i in range(len(w))])
        for i, row in enumerate(rows):
            correct = (np.r_[lm[i], margins[i]] > 0) == row["y"]
            out.writerow([row["task"], row["y"], *correct.astype(int)])
    print(dest, round(time.monotonic() - START, 1), flush=True)


if __name__ == "__main__":
    START = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=MODELS)
    for name in ("source", "heads", "panel", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
